"""Self-play driver, design A: Rust plays the games, Python runs the network.

The whole hot loop is a ping-pong of whole batches (docs/ARCHITECTURE.md, "Self-play
data flow")::

    managers = [_core.SelfPlayManager(seed + j, **settings) for j in range(2)]
    # round-robin (chesszero.inference.pipelined): for each manager in turn
    policy, wdl = pending[j].wait()          # its last batch, evaluated on the GPU
    mgr.apply_batch(policy, wdl)             # Rust, all cores, GIL released
    for game in mgr.drain_finished():
        writer.add(game)                     # buffers games; writes .npz chunks
    pieces, meta = mgr.prepare_batch()       # Rust: next leaves, compact (100 B each)
    pending[j] = net.submit(pieces, meta, j) # async: GPU works while the CPU goes on

Why this design first: a single copy of the model (no export step per generation),
everything debuggable from Python, and Python overhead is one call per few hundred
positions. Design B (Rust runs ONNX itself) is an optional Phase 3 optimisation behind
the same ``SelfPlayManager`` (see docs/ARCHITECTURE.md, "Design A vs B").

Two managers alternate so the CPU prepares batch k+1 while the GPU evaluates batch k
(the GPU queue never runs dry as long as Rust is faster than the network). Further
options: CUDA graphs / torch.compile with a fixed batch size (pad the last batch).

**A bias to know about:** games still in progress when the target count is reached are
thrown away. Short games finish first, so every generation slightly over-represents
them. With hundreds of games per generation the effect is small; KataGo-style
"continue the leftovers next generation" removes it if it ever matters.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import math
import os
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from chesszero import _core
from chesszero.config import Config
from chesszero.data.format import ChunkArrays, chunk_index, list_generation_chunks, write_chunk
from chesszero.inference import PIPELINE_DEPTH, InferenceNet, pipelined
from chesszero.model.base import ChessNet

GAMES_PER_CHUNK = 64
"""Games per ``.npz`` chunk (and per PGN file)."""


def manager_settings(cfg: Config, generation: int | None = None) -> dict[str, Any]:
    """Every ``SelfPlayManager`` keyword from the config (self-play + search sections)."""
    sp, s = cfg.selfplay, cfg.search
    sims_full, sims_fast = effective_sims(cfg, generation)
    return {
        "concurrent_games": sp.concurrent_games,
        "sims_full": sims_full,
        "sims_fast": sims_fast,
        "p_full": sp.p_full,
        "temperature": sp.temperature,
        "temperature_end": sp.temperature_end,
        "temperature_plies": sp.temperature_plies,
        "temperature_q_cutoff": sp.temperature_q_cutoff,
        "random_opening_plies": sp.random_opening_plies,
        "max_plies": sp.max_plies,
        "policy_softmax_temp": sp.policy_softmax_temp,
        "tree_reuse": sp.tree_reuse,
        "resign_enabled": False,  # switched on per generation by run_selfplay_generation
        "resign_threshold": sp.resign.threshold,
        "resign_disabled_fraction": sp.resign.disabled_fraction,
        "cpuct_init": s.cpuct_init,
        "cpuct_base": s.cpuct_base,
        "fpu_reduction": s.fpu_reduction,
        "root_fpu_reduction": s.root_fpu_reduction,
        "dynamic_fpu": s.dynamic_fpu,
        "dirichlet_alpha": s.dirichlet_alpha,
        "dirichlet_epsilon": s.dirichlet_epsilon,
        "dynamic_dirichlet_alpha": s.dynamic_dirichlet_alpha,
        "forced_playout_k": s.forced_playout_k,
        "policy_target_pruning": s.policy_target_pruning,
    }


def effective_sims(cfg: Config, generation: int | None) -> tuple[int, int]:
    """Return ``(sims_full, sims_fast)`` honoring optional early-generation ramp."""
    sp = cfg.selfplay
    if generation is not None and generation < sp.early_generations:
        sf = sp.early_sims_full or sp.sims_full
        sfast = sp.early_sims_fast or sp.sims_fast
        return sf, sfast
    return sp.sims_full, sp.sims_fast


def effective_games_per_generation(cfg: Config, generation: int) -> int:
    """Return ``games_per_generation`` honoring optional early-generation ramp."""
    sp = cfg.selfplay
    if generation < sp.early_generations and sp.early_games_per_generation > 0:
        return sp.early_games_per_generation
    return sp.games_per_generation


def selfplay_seed(cfg: Config, generation: int, games_done: int) -> int:
    """Seed derived from the run seed, the generation and how many games already exist,
    so a resumed generation does not replay the games it already wrote."""
    return (cfg.run.seed * 1_000_003 + generation * 10_007 + games_done) % 2**63


def autocast_dtype(cfg: Config, device: torch.device) -> torch.dtype | None:
    """bf16/fp16 autocast on CUDA as configured; plain fp32 on CPU."""
    if device.type != "cuda":
        return None
    return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(cfg.train.precision)


def inference_dtype(cfg: Config, device: torch.device) -> torch.dtype | None:
    """Weight dtype of the inference copy (see ``chesszero.inference``): bf16/fp16 on
    CUDA as configured, fp32 on CPU."""
    return autocast_dtype(cfg, device)


# --------------------------------------------------------------------------- output


def games_to_chunk(games: list[dict[str, Any]]) -> ChunkArrays:
    """Concatenate the per-game arrays from ``drain_finished`` into one chunk."""
    offsets = [np.zeros(1, dtype=np.uint32)]
    base = 0
    for g in games:
        offsets.append(g["policy_offsets"][1:].astype(np.uint32) + base)
        base += int(g["policy_offsets"][-1])

    def cat(name: str, dtype: type) -> np.ndarray:
        return np.concatenate([g[name] for g in games]).astype(dtype)

    return ChunkArrays(
        pieces=cat("pieces", np.uint64).reshape(-1, 12),
        meta=cat("meta", np.uint8).reshape(-1, 4),
        policy_offsets=np.concatenate(offsets),
        policy_index=cat("policy_index", np.uint16),
        policy_prob=cat("policy_prob", np.float16),
        result=cat("result", np.int8),
        root_wdl=cat("root_wdl", np.float16).reshape(-1, 3),
        plies_left=cat("plies_left", np.uint16),
        game_id=np.concatenate(
            [np.full(len(g["result"]), i, dtype=np.uint32) for i, g in enumerate(games)]
        ),
    )


def game_to_pgn(
    game: dict[str, Any],
    generation: int,
    round_no: int,
    sims: str,
    *,
    white: str | None = None,
    black: str | None = None,
    event: str = "chesszero self-play",
) -> str:
    """One game as PGN text (SAN moves from the start position)."""
    headers = {
        "Event": event,
        "Site": "?",
        "Date": _dt.date.today().strftime("%Y.%m.%d"),
        "Round": str(round_no),
        "White": white or f"chesszero gen {generation}",
        "Black": black or f"chesszero gen {generation}",
        "Result": game["result_str"],
        "Generation": str(generation),
        "Sims": sims,
        "Termination": game["termination"],
        "ResignDisabled": str(game["resign_disabled"]).lower(),
        "RandomOpeningPlies": str(game["random_opening_plies"]),
    }
    if game["would_have_resigned"]:
        headers["WouldHaveResigned"] = game["would_have_resigned"]
    tokens = []
    for i, san in enumerate(game["moves_san"]):
        if i % 2 == 0:
            tokens.append(f"{i // 2 + 1}.")
        tokens.append(san)
    tokens.append(game["result_str"])

    lines, line = [], ""
    for t in tokens:
        if line and len(line) + 1 + len(t) > 79:
            lines.append(line)
            line = t
        else:
            line = f"{line} {t}" if line else t
    lines.append(line)
    head = "\n".join(f'[{k} "{v}"]' for k, v in headers.items())
    return f"{head}\n\n" + "\n".join(lines) + "\n\n"


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def count_written_games(gen_dir: Path) -> tuple[int, int]:
    """``(games, next_chunk_index)`` for a generation directory.

    A chunk counts only once its ``.npz`` exists; the ``.npz`` is written *after* its
    PGN, so it is the commit marker. A PGN without its chunk is a crash leftover and is
    overwritten by the next write.
    """
    games, next_index = 0, 0
    for chunk in list_generation_chunks(gen_dir):
        k = chunk_index(chunk)
        assert k is not None
        pgn = gen_dir / f"games_{k:06d}.pgn"
        games += pgn.read_text(encoding="utf-8").count("[Event ")
        next_index = max(next_index, k + 1)
    return games, next_index


class ChunkWriter:
    """Buffers finished games; writes ``games_K.pgn`` then ``chunk_K.npz`` per chunk."""

    def __init__(self, gen_dir: Path, generation: int, next_index: int, sims: str) -> None:
        self.gen_dir = gen_dir
        self.generation = generation
        self.index = next_index
        self.sims = sims
        self.pending: list[dict[str, Any]] = []
        self.games_written = 0

    def add(self, game: dict[str, Any]) -> None:
        self.pending.append(game)
        if len(self.pending) >= GAMES_PER_CHUNK:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        self.gen_dir.mkdir(parents=True, exist_ok=True)
        first_round = self.index * GAMES_PER_CHUNK + 1
        pgn = "".join(
            game_to_pgn(g, self.generation, first_round + i, self.sims)
            for i, g in enumerate(self.pending)
        )
        _atomic_write_text(self.gen_dir / f"games_{self.index:06d}.pgn", pgn)
        write_chunk(
            self.gen_dir / f"chunk_{self.index:06d}.npz",
            games_to_chunk(self.pending),
            self.generation,
        )
        self.games_written += len(self.pending)
        self.index += 1
        self.pending = []


# --------------------------------------------------------------------------- driver


@dataclass
class SelfPlayStats:
    games: int = 0
    samples: int = 0
    plies: int = 0
    positions_evaluated: int = 0
    seconds: float = 0.0
    results: Counter[str] = field(default_factory=Counter)  # "1-0" / "0-1" / "1/2-1/2"
    terminations: Counter[str] = field(default_factory=Counter)
    stopped: bool = False
    recent_games_per_hour: float = 0.0  # over the last progress interval
    session: Any = None  # the SelfPlaySession used (keep it for the next generation)
    fresh_sims: int = 0  # simulations searched afresh (reused visits excluded)
    searches: int = 0
    # Resign-disabled games in which resignation would have triggered, and how many of
    # those the would-be resigner did not actually lose (false positives).
    resign_checks: int = 0
    resign_false_positives: int = 0

    @property
    def resign_false_positive_rate(self) -> float | None:
        return self.resign_false_positives / self.resign_checks if self.resign_checks else None

    def record(self, game: dict[str, Any]) -> None:
        self.games += 1
        self.samples += len(game["result"])
        self.plies += len(game["moves_uci"])
        self.results[game["result_str"]] += 1
        self.terminations[game["termination"]] += 1
        self.fresh_sims += int(game.get("fresh_sims", 0))
        self.searches += int(game.get("searches", 0))
        side = game["would_have_resigned"]
        if game["resign_disabled"] and side:
            self.resign_checks += 1
            lost = "0-1" if side == "w" else "1-0"
            self.resign_false_positives += game["result_str"] != lost

    def summary(self) -> str:
        g = max(self.games, 1)
        sims = f"{self.fresh_sims / self.searches:.0f} sims/move, " if self.searches else ""
        return (
            f"{self.games} games, {self.samples} samples, "
            f"avg {self.plies / g:.0f} plies, {sims}"
            f"W/D/L(white) {self.results['1-0']}/{self.results['1/2-1/2']}/{self.results['0-1']}, "
            f"{self.positions_evaluated / max(self.seconds, 1e-9):.0f} evals/s, "
            f"{3600 * self.games / max(self.seconds, 1e-9):.0f} games/h"
        )


class SelfPlaySession:
    """Self-play state that outlives a generation.

    Ending each generation by throwing away the ~``concurrent_games`` games still in
    progress wasted about 20% of self-play (on average they are half played), and made
    every generation start with nothing finishing for minutes. A session keeps:

    - the managers, so games in progress simply continue in the next generation with the
      new best net (KataGo does the same; a game played by two consecutive nets is fine
      as training data);
    - finished games beyond this generation's target (``carry``), written first next time;
    - the compiled inference copy, whose weights are updated in place (no recompiling).

    The loop keeps one per process. A restart starts a fresh session: games in memory
    are lost, games on disk are not. If the settings it was built for change (model size,
    simulations, concurrency...), :meth:`compatible` says so and a new one is built.
    """

    def __init__(
        self,
        cfg: Config,
        model: ChessNet,
        seed: int,
        generation: int | None = None,
        *,
        reuse_net: InferenceNet | None = None,
    ) -> None:
        self.key = self._key(cfg, generation)
        self.net_key = self._net_key(cfg)
        device = torch.device(cfg.run.device)
        per_manager = max(1, math.ceil(cfg.selfplay.concurrent_games / PIPELINE_DEPTH))
        if reuse_net is not None:
            reuse_net.load_weights(model)
            self.net = reuse_net
        else:
            self.net = InferenceNet(
                model,
                device,
                inference_dtype(cfg, device),
                max_batch=per_manager,
                compile=cfg.selfplay.compile_inference,
                fp8=cfg.selfplay.fp8_inference,
            )
        settings = manager_settings(cfg, generation)
        settings["concurrent_games"] = per_manager
        self.managers = [
            _core.SelfPlayManager((seed + 7919 * j) % 2**63, **settings)
            for j in range(PIPELINE_DEPTH)
        ]
        self.carry: list[dict[str, Any]] = []

    @staticmethod
    def _net_key(cfg: Config) -> tuple:
        per_manager = max(1, math.ceil(cfg.selfplay.concurrent_games / PIPELINE_DEPTH))
        return (
            repr(dataclasses.asdict(cfg.model)),
            per_manager,
            cfg.selfplay.compile_inference,
            cfg.selfplay.fp8_inference,
            cfg.run.device,
            cfg.train.precision,
        )

    @staticmethod
    def _key(cfg: Config, generation: int | None = None) -> tuple:
        settings = manager_settings(cfg, generation)
        for k in ("resign_enabled", "resign_threshold"):  # changed per generation instead
            settings.pop(k)
        return (
            repr(dataclasses.asdict(cfg.model)),
            repr(sorted(settings.items())),
            cfg.selfplay.compile_inference,
            cfg.selfplay.fp8_inference,
            cfg.run.device,
            cfg.train.precision,
        )

    def compatible(self, cfg: Config, generation: int | None = None) -> bool:
        return self._key(cfg, generation) == self.key

    def net_compatible(self, cfg: Config) -> bool:
        return self._net_key(cfg) == self.net_key


def run_selfplay_generation(
    cfg: Config,
    generation: int,
    model: ChessNet,
    out_dir: Path,
    *,
    progress_every_s: float = 30.0,
    should_stop: Callable[[], bool] | None = None,
    resign_threshold: float | None = None,
    timings: dict[str, float] | None = None,
    on_progress: Callable[[SelfPlayStats], None] | None = None,
    session: SelfPlaySession | None = None,
) -> SelfPlayStats:
    """Play ``cfg.selfplay.games_per_generation`` games with ``model`` and write chunks
    to ``out_dir/gen_<generation:05d>/``. Resumable: games already written count.

    ``model`` must already be on ``cfg.run.device``. Pass the same ``session`` every
    generation to keep games in progress (see :class:`SelfPlaySession`); without one, a
    throwaway session is used. ``on_progress(stats)`` is called every
    ``progress_every_s`` seconds. ``should_stop`` is polled once per batch; when it
    returns True the finished games are written and the function returns with
    ``stats.stopped`` set (the generation resumes on the next call).
    """
    gen_dir = Path(out_dir) / f"gen_{generation:05d}"
    done, next_index = count_written_games(gen_dir) if gen_dir.exists() else (0, 0)
    target = effective_games_per_generation(cfg, generation)
    stats = SelfPlayStats()
    if done >= target:
        return stats

    if session is None or not session.compatible(cfg, generation):
        reuse_net = session.net if (session is not None and session.net_compatible(cfg)) else None
        session = SelfPlaySession(
            cfg, model, selfplay_seed(cfg, generation, done), generation, reuse_net=reuse_net
        )
    else:
        session.net.load_weights(model)
    resign_on = generation >= cfg.selfplay.resign.enabled_from_generation
    threshold = cfg.selfplay.resign.threshold if resign_threshold is None else resign_threshold
    for mgr in session.managers:
        mgr.set_resign(resign_on, threshold)

    sf, sfast = effective_sims(cfg, generation)
    sims = f"{sf}/{sfast}"
    writer = ChunkWriter(gen_dir, generation, next_index, sims)
    start = last_report = time.perf_counter()
    last_games = 0

    def written() -> int:
        return done + writer.games_written + len(writer.pending)

    def take(games: list[dict[str, Any]]) -> None:
        for game in games:
            if written() < target:
                writer.add(game)
                stats.record(game)
            else:
                session.carry.append(game)

    carried, session.carry = session.carry, []
    take(carried)

    def submit(slot: int, _mgr: Any, pieces: np.ndarray, meta: np.ndarray) -> Any:
        stats.positions_evaluated += len(pieces)
        return session.net.submit(pieces, meta, slot)

    def after_apply(mgr: Any) -> bool:
        nonlocal last_report, last_games
        take(mgr.drain_finished())
        now = time.perf_counter()
        if now - last_report >= progress_every_s:
            stats.seconds = now - start
            stats.recent_games_per_hour = 3600 * (stats.games - last_games) / (now - last_report)
            print(f"[selfplay gen {generation}] {stats.summary()}", flush=True)
            if on_progress is not None:
                on_progress(stats)
            last_report, last_games = now, stats.games
        if should_stop is not None and should_stop():
            stats.stopped = True
            return False
        return written() < target

    if written() < target:
        pipelined(session.managers, submit, after_apply, timings)
    writer.flush()
    stats.seconds = time.perf_counter() - start
    stats.session = session
    return stats
