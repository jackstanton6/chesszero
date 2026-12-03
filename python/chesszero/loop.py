"""The AlphaZero generation loop: self-play -> train -> gate, resumable at any stage.

State lives in ``runs/<run>/state.json``::

    {"generation": G, "best_generation": B, "stage": "selfplay" | "train" | "gate"}

- **selfplay**: the best net (checkpoint B) plays ``games_per_generation`` games into
  ``selfplay/gen_G``. Resumable chunk by chunk.
- **train**: checkpoint G (the newest) is trained on the replay window into checkpoint
  G + 1. A crash restarts this stage from checkpoint G.
- **gate**: G + 1 plays B. If it is promoted (``eval.gating.should_promote``), it becomes
  the best net. Then G += 1 and the next generation starts with self-play.

Every stage writes its outputs atomically *before* ``state.json`` moves on, so killing the
process at any moment (Ctrl-C, a crash, a Windows-update reboot) loses at most the
current stage's work. ``PAUSE`` in the run directory stops the loop at the next safe
point (between stages, or between self-play batches); delete it and run again to go on.

What an RL run must keep, and why (this is the whole "state"): the newest weights and
optimiser state (to keep training), the best weights (to keep generating data), the
replay data on disk (the window), and the counters that size the window and the LR
warm-up (``samples_total``, ``train_steps_total`` in each checkpoint's meta.json).
"""

from __future__ import annotations

import dataclasses
import functools
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from chesszero.config import Config
from chesszero.eval.elo import chained_elo, elo_diff
from chesszero.eval.gating import decide_early, should_promote
from chesszero.eval.match import MatchResult, play_match
from chesszero.metrics import MetricLogger, make_logger
from chesszero.model import build_model
from chesszero.selfplay.driver import SelfPlayStats, inference_dtype, run_selfplay_generation
from chesszero.train.checkpoint import (
    load_checkpoint,
    load_metas,
    read_state,
    save_checkpoint,
    update_meta,
    write_state,
)
from chesszero.train.trainer import train_generation

MIN_RESIGN_CHECKS = 20
"""Resign-disabled games that would have resigned needed before the threshold moves."""


def adjust_resign_threshold(
    threshold: float, checks: int, false_positives: int, max_rate: float
) -> float:
    """Move the resign threshold halfway towards -1 if resigning would have been wrong in
    more than ``max_rate`` of the checked games (the resign-disabled games in which it
    would have triggered). Halving the distance (-0.9 -> -0.95 -> -0.975) never reaches
    -1, which would switch resignation off silently. Never moves the other way: a
    threshold that is too strict only costs time; one that is too loose corrupts data.
    """
    if checks < MIN_RESIGN_CHECKS or false_positives / checks <= max_rate:
        return threshold
    return -1.0 + (threshold + 1.0) / 2.0


def run_dir_for(cfg: Config) -> Path:
    return Path(cfg.run.out_dir) / cfg.run.name


def search_settings(cfg: Config) -> dict[str, Any]:
    return dataclasses.asdict(cfg.search)


def ensure_initialised(cfg: Config, run_dir: Path) -> dict[str, Any]:
    """Create checkpoint 0 (a fresh, seeded, untrained net) and ``state.json`` on the
    first start; return the current state."""
    state = read_state(run_dir)
    if state is not None:
        return state
    torch.manual_seed(cfg.run.seed)
    model = build_model(cfg.model)
    meta = {"parent": None, "games_total": 0, "samples_total": 0, "train_steps_total": 0}
    save_checkpoint(run_dir, 0, model, meta)
    state = {"generation": 0, "best_generation": 0, "stage": "selfplay"}
    write_state(run_dir, state)
    return state


def _pause_requested(run_dir: Path) -> bool:
    return (run_dir / "PAUSE").exists()


def run_gating(
    cfg: Config, run_dir: Path, candidate: int, best: int
) -> tuple[bool, MatchResult | None]:
    """Candidate vs best. ``gating.games == 0`` promotes without playing."""
    if cfg.gating.games <= 0:
        return True, None
    device = torch.device(cfg.run.device)
    a = load_checkpoint(run_dir, candidate, device=device).model
    b = load_checkpoint(run_dir, best, device=device).model
    result = play_match(
        a,
        b,
        games=cfg.gating.games,
        sims=cfg.gating.sims,
        seed=cfg.run.seed * 31 + candidate,
        device=device,
        dtype=inference_dtype(cfg, device),
        compile=cfg.selfplay.compile_inference,
        opening_plies=cfg.gating.opening_plies,
        max_plies=cfg.selfplay.max_plies,
        concurrency=cfg.selfplay.concurrent_games,
        search=search_settings(cfg),
        pgn_path=run_dir / "gating" / f"gen_{candidate:05d}.pgn",
        name_a=f"gen {candidate}",
        name_b=f"gen {best}",
        round_games=cfg.gating.round_games,
        decide=functools.partial(decide_early, cfg.gating),
    )
    if result.decided_early is not None:
        return result.decided_early, result
    promoted = should_promote(cfg.gating, result.wins, result.draws, result.losses)
    return promoted, result


def _log_selfplay(logger: MetricLogger, stats: SelfPlayStats, generation: int) -> None:
    g = max(stats.games, 1)
    white_score = (stats.results["1-0"] + 0.5 * stats.results["1/2-1/2"]) / g
    logger.scalar("selfplay/games", stats.games, generation)
    logger.scalar("selfplay/avg_plies", stats.plies / g, generation)
    logger.scalar("selfplay/draw_rate", stats.results["1/2-1/2"] / g, generation)
    logger.scalar("selfplay/white_score", white_score, generation)
    logger.scalar(
        "selfplay/games_per_hour", 3600 * stats.games / max(stats.seconds, 1e-9), generation
    )
    for name, count in stats.terminations.items():
        logger.scalar(f"selfplay/termination_{name}", count / g, generation)


def run_stage(
    cfg: Config,
    run_dir: Path,
    state: dict[str, Any],
    logger: MetricLogger,
    cache: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Run the stage ``state`` points at; return ``(new_state, stopped_early)``.

    ``cache`` carries the replay buffer between generations within one process.
    """
    cache = {} if cache is None else cache
    gen, best, stage = state["generation"], state["best_generation"], state["stage"]
    started = time.perf_counter()

    def took() -> str:
        seconds = time.perf_counter() - started
        logger.scalar(f"time/{stage}_seconds", seconds, gen)
        return f"[{seconds:.0f}s]"

    device = torch.device(cfg.run.device)

    if stage == "selfplay":
        ckpt = load_checkpoint(run_dir, best, device=device)
        model = ckpt.model
        threshold = state.get("resign_threshold", cfg.selfplay.resign.threshold)
        # Games before this generation (newest checkpoint's count) give a monotonic
        # x-axis for live progress across generations and restarts.
        newest = load_metas(run_dir).get(gen, {})
        games_before = int(newest.get("games_total", 0))

        def live(stats: SelfPlayStats) -> None:
            step = games_before + stats.games
            g = max(stats.games, 1)
            logger.scalar("live/generation", gen, step)
            logger.scalar("live/games_this_generation", stats.games, step)
            logger.scalar(
                "live/evals_per_second", stats.positions_evaluated / max(stats.seconds, 1e-9), step
            )
            # Over the last progress interval: the current rate, not the average since
            # the generation began (which starts near zero while no game has finished).
            logger.scalar("live/games_per_hour", stats.recent_games_per_hour, step)
            logger.scalar("live/avg_plies", stats.plies / g, step)
            logger.scalar("live/draw_rate", stats.results["1/2-1/2"] / g, step)

        stats = run_selfplay_generation(
            cfg,
            gen,
            model,
            run_dir / "selfplay",
            should_stop=lambda: _pause_requested(run_dir),
            resign_threshold=threshold,
            on_progress=live,
            session=cache.get("selfplay"),
        )
        cache["selfplay"] = stats.session  # keeps games in progress for the next generation
        if stats.stopped:
            return state, True
        new_threshold = adjust_resign_threshold(
            threshold,
            stats.resign_checks,
            stats.resign_false_positives,
            cfg.selfplay.resign.max_false_positive_rate,
        )
        if stats.resign_checks:
            rate = stats.resign_false_positive_rate
            logger.scalar("selfplay/resign_false_positive_rate", rate, gen)
            print(
                f"[gen {gen}] resign check: {stats.resign_false_positives}/"
                f"{stats.resign_checks} would-be resignations were wrong ({100 * rate:.1f}%)"
                + (
                    f"; threshold {threshold:.3f} -> {new_threshold:.3f}"
                    if new_threshold != threshold
                    else ""
                ),
                flush=True,
            )
        logger.scalar("selfplay/resign_threshold", new_threshold, gen)
        state = {**state, "resign_threshold": new_threshold}
        if stats.games:
            _log_selfplay(logger, stats, gen)
            print(f"[gen {gen}] self-play (net {best}): {stats.summary()} {took()}", flush=True)
            print(f"[gen {gen}] terminations: {dict(stats.terminations)}", flush=True)
        state = {**state, "stage": "train"}

    elif stage == "train":
        result = train_generation(cfg, run_dir, gen, buffer=cache.get("buffer"), logger=logger)
        cache["buffer"] = result.buffer
        m = result.metrics
        print(
            f"[gen {gen}] trained -> gen {gen + 1}: {result.steps} steps on "
            f"{result.window_samples} samples ({result.new_samples} new); "
            f"policy {m['policy_loss']:.3f} (kl {m['policy_kl']:.3f}), "
            f"value {m['value_loss']:.3f}, entropy {m['policy_entropy']:.2f} {took()}",
            flush=True,
        )
        state = {**state, "stage": "gate"}

    elif stage == "gate":
        candidate = gen + 1
        promoted, match = run_gating(cfg, run_dir, candidate, best)
        gating: dict[str, Any] = {"opponent": best, "promoted": promoted}
        if match is not None:
            gating |= {"w": match.wins, "d": match.draws, "l": match.losses, "score": match.score}
            if match.decided_early is not None:
                gating["stopped_early_after"] = match.games
            logger.scalar("gating/score", match.score, candidate)
            logger.scalar("gating/elo", elo_diff(match.score), candidate)
            print(
                f"[gen {gen}] gating gen {candidate} vs gen {best}: "
                f"+{match.wins} ={match.draws} -{match.losses} "
                f"({100 * match.score:.1f}%, {elo_diff(match.score):+.0f} Elo) -> "
                f"{'promoted' if promoted else 'rejected'} {took()}",
                flush=True,
            )
        logger.scalar("gating/promoted", float(promoted), candidate)
        update_meta(run_dir, candidate, gating=gating)
        # Running Elo vs gen 0 by chaining gating results (inflated; see chained_elo).
        ratings = chained_elo(load_metas(run_dir))
        new_best = candidate if promoted else best
        if candidate in ratings:
            logger.scalar("elo/candidate", ratings[candidate][0], candidate)
        if new_best in ratings:
            elo, err = ratings[new_best]
            logger.scalar("elo/best", elo, candidate)
            print(
                f"[gen {gen}] best net: gen {new_best}, {elo:+.0f} +/- {2 * err:.0f} Elo "
                "vs gen 0 (chained gating Elo)",
                flush=True,
            )
        state = {
            **state,
            "generation": candidate,
            "best_generation": candidate if promoted else best,
            "stage": "selfplay",
        }
    else:
        raise ValueError(f"unknown stage {stage!r} in state.json")

    write_state(run_dir, state)
    return state, False


def run_loop(cfg: Config, max_generations: int | None = None) -> dict[str, Any]:
    """Run until checkpoint ``max_generations`` (default ``cfg.run.max_generations``)
    exists and has been gated, or a ``PAUSE`` file appears. Resumes from ``state.json``.
    Returns the final state."""
    run_dir = run_dir_for(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8"
    )
    state = ensure_initialised(cfg, run_dir)
    limit = cfg.run.max_generations if max_generations is None else max_generations
    logger = make_logger(cfg.run.logging, run_dir / "tb")
    cache: dict[str, Any] = {}
    try:
        while not (state["generation"] >= limit and state["stage"] == "selfplay"):
            if _pause_requested(run_dir):
                print(f"PAUSE found in {run_dir}: stopping (delete it to continue)")
                break
            state, stopped = run_stage(cfg, run_dir, state, logger, cache)
            if stopped:
                print(f"PAUSE found in {run_dir}: stopped during self-play")
                break
    finally:
        logger.close()
    return state
