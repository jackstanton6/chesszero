"""Replay buffer: a sliding window over the most recent self-play samples.

Why a window? Old games were played by weaker nets; training on them forever would
drag the network back. Training only on the newest generation overfits to it. A window
over the last few hundred thousand to few million samples is the standard compromise.

Window size grows with the total number of samples generated so far, ``N`` (KataGo,
Wu 2019, appendix)::

    window(N) = c * (1 + beta * ((N / c) ** alpha - 1) / alpha)

clamped to [min_samples, max_samples] (and never more than N). Early on the window is
small (the data changes fast); later it grows so the net sees more diverse positions.

Memory: at ~250 bytes/sample, a 2 M-sample window is ~0.5 GB of RAM, so the whole
window lives in memory as numpy arrays; no DataLoader workers needed (good on Windows).
Eviction works on whole chunks, so the window can exceed its target by up to one chunk.
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path

import numpy as np

from chesszero.config import WindowCfg
from chesszero.constants import POLICY_SIZE
from chesszero.data.format import ChunkArrays, read_chunk


def window_size(total_samples: int, cfg: WindowCfg) -> int:
    """KataGo-style window size for ``total_samples`` generated so far."""
    if total_samples <= 0:
        return 0
    raw = cfg.c * (1 + cfg.beta * ((total_samples / cfg.c) ** cfg.alpha - 1) / cfg.alpha)
    clamped = min(max(raw, cfg.min_samples), cfg.max_samples)
    return int(min(clamped, total_samples))


def steps_for_generation(new_samples: int, batch_size: int, target_reuse: float) -> int:
    """Training steps so each new sample is used ``target_reuse`` times on average."""
    return max(1, math.ceil(new_samples * target_reuse / batch_size))


def list_chunks(selfplay_dir: Path, up_to_generation: int) -> list[Path]:
    """Every chunk of generations ``0..=up_to_generation``, oldest first."""
    paths = []
    for gen_dir in sorted(Path(selfplay_dir).glob("gen_*")):
        if int(gen_dir.name.split("_")[1]) <= up_to_generation:
            paths.extend(sorted(gen_dir.glob("chunk_*.npz")))
    return paths


class ReplayBuffer:
    """Holds the newest ``window_size`` samples from chunk files, in RAM."""

    def __init__(self, cfg: WindowCfg, rng: np.random.Generator, value_q_mix: float = 0.0) -> None:
        self.cfg = cfg
        self.rng = rng
        self.value_q_mix = value_q_mix
        self.total_samples_seen = 0
        self.chunks: deque[ChunkArrays] = deque()
        self._flat: dict[str, np.ndarray] | None = None

    def add_chunks(self, paths: list[Path]) -> int:
        """Load new chunks (oldest first) and evict the oldest samples beyond the window.
        Returns the number of samples added."""
        added = 0
        for path in paths:
            chunk, _ = read_chunk(path)
            self.chunks.append(chunk)
            added += chunk.num_samples
        self.total_samples_seen += added
        self._evict()
        return added

    def fill_newest(self, paths: list[Path], total_samples_seen: int) -> None:
        """Rebuild the window after a restart: ``paths`` are all chunks (oldest first),
        ``total_samples_seen`` the run's total so far. Loads only the newest chunks the
        window needs."""
        self.chunks.clear()
        self.total_samples_seen = total_samples_seen
        target = window_size(total_samples_seen, self.cfg)
        size = 0
        for path in reversed(paths):
            if size >= target:
                break
            chunk, _ = read_chunk(path)
            self.chunks.appendleft(chunk)
            size += chunk.num_samples
        self._flat = None

    def _evict(self) -> None:
        target = window_size(self.total_samples_seen, self.cfg)
        size = len(self)
        while self.chunks and size - self.chunks[0].num_samples >= target:
            size -= self.chunks.popleft().num_samples
        self._flat = None

    def __len__(self) -> int:
        return sum(c.num_samples for c in self.chunks)

    def _flatten(self) -> dict[str, np.ndarray]:
        """Concatenate the window once per change, so sampling is pure indexing."""
        if self._flat is None:
            chunks = list(self.chunks)
            offsets, base = [np.zeros(1, dtype=np.int64)], 0
            for c in chunks:
                offsets.append(c.policy_offsets[1:].astype(np.int64) + base)
                base += int(c.policy_offsets[-1])
            self._flat = {
                "pieces": np.concatenate([c.pieces for c in chunks]),
                "meta": np.concatenate([c.meta for c in chunks]),
                "offsets": np.concatenate(offsets),
                "index": np.concatenate([c.policy_index for c in chunks]).astype(np.int64),
                "prob": np.concatenate([c.policy_prob for c in chunks]).astype(np.float32),
                "result": np.concatenate([c.result for c in chunks]),
                "root_wdl": np.concatenate([c.root_wdl for c in chunks]).astype(np.float32),
                "plies_left": np.concatenate([c.plies_left for c in chunks]),
            }
        return self._flat

    def sample_batch(self, batch_size: int) -> dict[str, np.ndarray]:
        """Uniformly sample a batch (with replacement).

        Returns ``pieces`` (B, 12) int64 and ``meta`` (B, 4) uint8 (the compact position;
        expand with ``unpack_planes_torch`` on the GPU), ``policy`` (B, 1858) f32 search
        probabilities, ``legal_mask`` (B, 1858) bool, ``wdl`` (B, 3) f32 targets and
        ``plies_left`` (B,) f32.
        """
        if len(self) == 0:
            raise ValueError("replay buffer is empty")
        return self.batch_at(self.rng.integers(0, len(self), size=batch_size))

    def batch_at(self, idx: np.ndarray) -> dict[str, np.ndarray]:
        """The batch made of window samples ``idx`` (see :meth:`sample_batch`)."""
        f = self._flatten()
        batch_size = len(idx)

        # Ragged gather of each sample's policy entries without a Python loop:
        # entry j of the flattened selection belongs to row rows[j] and lives at pos[j].
        starts = f["offsets"][idx]
        lens = f["offsets"][idx + 1] - starts
        rows = np.repeat(np.arange(batch_size), lens)
        first_of_row = np.repeat(np.cumsum(lens) - lens, lens)
        pos = np.repeat(starts, lens) + (np.arange(lens.sum()) - first_of_row)
        policy = np.zeros((batch_size, POLICY_SIZE), dtype=np.float32)
        legal = np.zeros((batch_size, POLICY_SIZE), dtype=bool)
        policy[rows, f["index"][pos]] = f["prob"][pos]
        legal[rows, f["index"][pos]] = True
        policy /= policy.sum(axis=1, keepdims=True)  # undo float16 rounding

        # Game result z as a one-hot W/D/L from the side to move: +1 -> W, 0 -> D, -1 -> L.
        z = np.eye(3, dtype=np.float32)[1 - f["result"][idx].astype(np.int64)]
        wdl = (1 - self.value_q_mix) * z + self.value_q_mix * f["root_wdl"][idx]

        return {
            "pieces": f["pieces"][idx].view(np.int64),
            "meta": f["meta"][idx],
            "policy": policy,
            "legal_mask": legal,
            "wdl": wdl,
            "plies_left": f["plies_left"][idx].astype(np.float32),
        }
