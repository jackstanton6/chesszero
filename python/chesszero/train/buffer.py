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
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from chesszero.config import WindowCfg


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


class ReplayBuffer:
    """Holds the newest ``window_size`` samples from chunk files, in RAM."""

    def __init__(self, cfg: WindowCfg, rng: np.random.Generator) -> None:
        self.cfg = cfg
        self.rng = rng
        self.total_samples_seen = 0

    def add_chunks(self, paths: list[Path]) -> None:
        """Load new chunks and evict the oldest samples beyond the window.

        TODO(phase2)
        """
        raise NotImplementedError("phase 2: load chunks into the window")

    def sample_batch(self, batch_size: int) -> dict[str, np.ndarray]:
        """Uniformly sample a batch: planes inputs, dense policy targets (B, 1858) with
        a legal-move mask, WDL targets (B, 3), moves-left targets.

        TODO(phase2)
        """
        raise NotImplementedError("phase 2: sample a training batch")

    def __len__(self) -> int:
        return 0
