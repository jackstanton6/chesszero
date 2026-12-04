"""The AlphaZero generation loop: self-play -> train -> gate, resumable at any stage.

State lives in ``runs/<run>/state.json``::

    {"generation": G, "best_generation": B, "stage": "selfplay" | "train" | "gate"}

- **selfplay**: the best net (checkpoint B) plays ``games_per_generation`` games into
  ``selfplay/gen_G``. Resumable chunk by chunk.
- **train**: checkpoint G (the newest) is trained on the replay window into checkpoint
  G + 1. A crash restarts this stage from checkpoint G.
- **gate**: G + 1 plays B. If it is promoted (``eval.gating.should_promote``), it becomes
  the best net. Then G += 1 and the next generation starts with self-play.

**Regression rollback.** A rejected candidate is normally still trained further (as in
AlphaGo Zero: it is only *not used* for self-play). But a candidate scoring below
``gating.regression_floor`` (45%) is worse than the net it came from, which usually means
a bad step (an LR spike, a numerical blow-up) rather than noise. Then ``state.json`` gets
``"train_from": B`` and the next train stage starts again from the best net's weights and
optimiser state, so later generations do not build on the damage.
"""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from chesszero.config import Config
from chesszero.eval.anchor import run_anchor
from chesszero.eval.elo import elo_diff
from chesszero.eval.gating import decide_early, effective_gating_cfg, should_promote
from chesszero.eval.match import MatchResult, play_match
from chesszero.eval.progress import anchor_results, record_anchor, write_progress
from chesszero.inference import PIPELINE_DEPTH, InferenceNet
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
    threshold: float,
    checks: int,
    false_positives: int,
    max_rate: float,
    *,
    target_threshold: float | None = None,
    relax_rate: float = 0.0,
    relax_min_checks: int = 100,
) -> float:
    """Adapt the resign threshold based on false-positive checks.

    - If FP rate exceeds ``max_rate`` (with at least ``MIN_RESIGN_CHECKS`` checks), move
      halfway towards -1 (-0.9 -> -0.95 -> -0.975).
    - If ``target_threshold`` is given and FP rate is below ``relax_rate`` over at least
      ``relax_min_checks`` checks while ``threshold < target_threshold``, gently step 25%
      back toward ``target_threshold`` so an early strict threshold does not handicap the
      whole run once the value head matures.
    """
    if checks >= MIN_RESIGN_CHECKS and false_positives / checks > max_rate:
        return -1.0 + (threshold + 1.0) / 2.0
    if (
        target_threshold is not None
        and relax_rate > 0.0
        and checks >= relax_min_checks
        and threshold < target_threshold
        and false_positives / checks <= relax_rate
    ):
        return min(target_threshold, threshold + 0.25 * (target_threshold - threshold))
    return threshold


def run_dir_for(cfg: Config) -> Path:
    return Path(cfg.run.out_dir) / cfg.run.name


def search_settings(cfg: Config, *, for_match: bool = False) -> dict[str, Any]:
    """``SelfPlayManager`` search keywords from the config. ``for_match``: the settings
    every match (gating, ladder, ``chesszero match``) uses: no noise or forced playouts,
    the match root FPU, and self-play's policy softmax temperature."""
    s = dataclasses.asdict(cfg.search)
    if for_match:
        s["policy_softmax_temp"] = cfg.selfplay.policy_softmax_temp
        s["root_fpu_reduction"] = (
            cfg.search.fpu_reduction
            if cfg.gating.root_fpu_reduction is None
            else cfg.gating.root_fpu_reduction
        )
        s["dirichlet_epsilon"] = 0.0
        s["forced_playout_k"] = 0.0
        s["policy_target_pruning"] = False
        if cfg.gating.max_leaves_per_tree is not None:
            s["max_leaves_per_tree"] = cfg.gating.max_leaves_per_tree
    return s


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


def _gating_nets(
    cfg: Config,
    model_a: Any,
    model_b: Any,
    cache: dict[str, Any] | None,
) -> tuple[InferenceNet, InferenceNet] | None:
    """Return cached compiled ``(net_a, net_b)`` for gating, building once per process."""
    if cache is None:
        return None
    step = 2 * PIPELINE_DEPTH
    games = -(-cfg.gating.games // step) * step
    round_size = (
        games
        if cfg.gating.round_games <= 0
        else -(-min(cfg.gating.round_games, games) // step) * step
    )
    in_flight = -(-cfg.selfplay.concurrent_games // PIPELINE_DEPTH)
    max_batch = in_flight + min(in_flight, round_size // PIPELINE_DEPTH)
    key = (
        repr(dataclasses.asdict(cfg.model)),
        cfg.run.device,
        cfg.train.precision,
        cfg.selfplay.compile_inference,
        cfg.selfplay.fp8_inference,
        max_batch,
    )
    entry = cache.get("gating_nets")
    if entry is None or entry[0] != key:
        device = torch.device(cfg.run.device)
        dtype = inference_dtype(cfg, device)
        net_a = InferenceNet(
            model_a,
            device,
            dtype,
            max_batch=max_batch,
            compile=cfg.selfplay.compile_inference,
            fp8=cfg.selfplay.fp8_inference,
        )
        net_b = InferenceNet(
            model_b,
            device,
            dtype,
            max_batch=max_batch,
            compile=cfg.selfplay.compile_inference,
            fp8=cfg.selfplay.fp8_inference,
        )
        cache["gating_nets"] = (key, (net_a, net_b))
        return net_a, net_b
    return entry[1]


def run_gating(
    cfg: Config,
    run_dir: Path,
    candidate: int,
    best: int,
    cache: dict[str, Any] | None = None,
) -> tuple[bool, MatchResult | None]:
    """Candidate vs best. ``gating.games == 0`` promotes without playing."""
    if cfg.gating.games <= 0:
        return True, None
    gcfg = effective_gating_cfg(cfg.gating, candidate)
    device = torch.device(cfg.run.device)
    a = load_checkpoint(run_dir, candidate, device=device).model
    b = load_checkpoint(run_dir, best, device=device).model
    nets = _gating_nets(cfg, a, b, cache)

    def _decide(res: MatchResult) -> bool | None:
        return decide_early(gcfg, res.wins, res.draws, res.losses, stderr=res.stderr)

    result = play_match(
        a,
        b,
        games=gcfg.games,
        sims=gcfg.sims,
        seed=cfg.run.seed * 31 + candidate,
        device=device,
        dtype=inference_dtype(cfg, device),
        compile=cfg.selfplay.compile_inference,
        fp8=cfg.selfplay.fp8_inference,
        opening_plies=gcfg.opening_plies,
        max_plies=cfg.selfplay.max_plies,
        concurrency=cfg.selfplay.concurrent_games,
        search=search_settings(cfg, for_match=True),
        pgn_path=run_dir / "gating" / f"gen_{candidate:05d}.pgn",
        name_a=f"gen {candidate}",
        name_b=f"gen {best}",
        round_games=gcfg.round_games,
        decide_result=_decide,
        nets=nets,
        resign_threshold=gcfg.resign_threshold,
    )
    if result.decided_early is not None:
        return result.decided_early, result
    promoted = should_promote(gcfg, result.wins, result.draws, result.losses)
    return promoted, result


def _log_selfplay(logger: MetricLogger, stats: SelfPlayStats, generation: int) -> None:
    g = max(stats.games, 1)
    draws = stats.results["1/2-1/2"]
    white_score = (stats.results["1-0"] + 0.5 * draws) / g
    logger.scalar("selfplay/games", stats.games, generation)
    logger.scalar("selfplay/avg_plies", stats.plies / g, generation)
    logger.scalar("selfplay/draw_rate", draws / g, generation)
    logger.scalar("selfplay/decisive_rate", (g - draws) / g, generation)
    logger.scalar("selfplay/resign_rate", stats.terminations.get("resign", 0) / g, generation)
    logger.scalar("selfplay/white_score", white_score, generation)
    logger.scalar(
        "selfplay/evals_per_sec",
        stats.positions_evaluated / max(stats.seconds, 1e-9),
        generation,
    )
    if stats.searches:
        logger.scalar("selfplay/sims_per_move", stats.fresh_sims / stats.searches, generation)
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

    ``cache`` carries the self-play session, gating inference copies, and replay buffer
    between generations within one process.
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
        cache["selfplay"] = stats.session
        if stats.stopped:
            return state, True
        new_threshold = adjust_resign_threshold(
            threshold,
            stats.resign_checks,
            stats.resign_false_positives,
            cfg.selfplay.resign.max_false_positive_rate,
            target_threshold=cfg.selfplay.resign.threshold,
            relax_rate=cfg.selfplay.resign.relax_false_positive_rate,
            relax_min_checks=cfg.selfplay.resign.relax_min_checks,
        )
        if stats.resign_checks:
            rate = stats.resign_false_positive_rate
            assert rate is not None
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
        train_from = state.get("train_from")
        if train_from is not None:
            print(
                f"[gen {gen}] training from best net gen {train_from} (regression rollback)",
                flush=True,
            )
        result = train_generation(
            cfg,
            run_dir,
            gen,
            buffer=cache.get("buffer"),
            logger=logger,
            train_cache=cache,
            init_from=train_from,
        )
        cache["buffer"] = result.buffer
        m = result.metrics
        val_str = ""
        if result.val_metrics:
            vm = result.val_metrics
            val_str = f" | val kl {vm['policy_kl']:.3f}, v {vm['value_loss']:.3f}"
        print(
            f"[gen {gen}] trained -> gen {gen + 1}: {result.steps} steps on "
            f"{result.window_samples} samples ({result.new_samples} new); "
            f"policy {m['policy_loss']:.3f} (kl {m['policy_kl']:.3f}), "
            f"value {m['value_loss']:.3f}, entropy {m['policy_entropy']:.2f}{val_str} {took()}",
            flush=True,
        )
        state = {k: v for k, v in state.items() if k != "train_from"} | {"stage": "gate"}

    elif stage == "gate":
        candidate = gen + 1
        promoted, match = run_gating(cfg, run_dir, candidate, best, cache=cache)
        gcfg = effective_gating_cfg(cfg.gating, candidate)
        gating: dict[str, Any] = {"opponent": best, "mode": gcfg.mode, "promoted": promoted}
        if match is not None:
            gating |= {
                "w": match.wins,
                "d": match.draws,
                "l": match.losses,
                "score": match.score,
                "pentanomial": list(match.pentanomial),
            }
            if match.decided_early is not None:
                gating["stopped_early_after"] = match.games
            logger.scalar("gating/score", match.score, candidate)
            logger.scalar("gating/elo", elo_diff(match.score), candidate)
            print(
                f"[gen {gen}] gating ({gcfg.mode}) gen {candidate} vs gen {best}: "
                f"+{match.wins} ={match.draws} -{match.losses} "
                f"({100 * match.score:.1f}%, {elo_diff(match.score):+.0f} Elo) -> "
                f"{'promoted' if promoted else 'rejected'} {took()}",
                flush=True,
            )
        logger.scalar("gating/promoted", float(promoted), candidate)
        update_meta(run_dir, candidate, gating=gating)
        ratings = {e["generation"]: e for e in write_progress(run_dir)["entries"]}
        new_best = candidate if promoted else best
        if candidate in ratings:
            logger.scalar("elo/candidate", ratings[candidate]["elo"], candidate)
        if new_best in ratings:
            e = ratings[new_best]
            logger.scalar("elo/best", e["elo"], candidate)
            print(
                f"[gen {gen}] best net: gen {new_best}, self-play Elo {e['elo']:+.0f} "
                f"+/- {e['ci95']:.0f} vs the run's first net (relative, inflated; the "
                "Stockfish anchor gives the comparable number)",
                flush=True,
            )
        regressed = match is not None and not promoted and match.score < cfg.gating.regression_floor
        if regressed:
            print(
                f"[gen {gen}] gen {candidate} scored below the regression floor "
                f"({100 * cfg.gating.regression_floor:.0f}%): next training restarts from "
                f"gen {best}",
                flush=True,
            )
        logger.scalar("gating/rollback", float(regressed), candidate)
        state = {
            **state,
            "generation": candidate,
            "best_generation": candidate if promoted else best,
            "stage": "selfplay",
        }
        if regressed:
            state["train_from"] = best
    else:
        raise ValueError(f"unknown stage {stage!r} in state.json")

    write_state(run_dir, state)
    acfg = cfg.ladder.anchor
    # Every n gated generations, anchor whichever net is best then (gen 0 is random
    # weights: never). Keyed on the generation just gated, not the best one, so a
    # rejected candidate neither skips an anchor nor triggers one on an old net.
    if (
        stage == "gate"
        and acfg.enabled
        and state["generation"] % max(1, acfg.every_n_generations) == 0
        and state["best_generation"] > 0
    ):
        anchor_generation(cfg, run_dir, state["best_generation"], logger)
    return state, False


def anchor_generation(
    cfg: Config,
    run_dir: Path,
    generation: int,
    logger: MetricLogger | None = None,
    *,
    force: bool = False,
) -> dict[str, Any] | None:
    """Rate ``generation`` against Stockfish (``eval.anchor``) unless it already was;
    record it and rebuild ``progress.json``. A failure (no Stockfish, a crashed engine)
    is reported and skipped, never fatal: the anchor is measurement only."""
    acfg = cfg.ladder.anchor
    done = anchor_results(run_dir)
    if generation in done and not force:
        return done[generation]
    earlier = [r["elo"] for g, r in sorted(done.items()) if g < generation]
    device = torch.device(cfg.run.device)
    model = load_checkpoint(run_dir, generation, device=device).model
    net = InferenceNet(
        model,
        device,
        inference_dtype(cfg, device),
        # A round has up to round_games searches in flight, each adding up to
        # leaves_per_search leaves to a batch.
        max_batch=max(2, acfg.round_games + acfg.round_games % 2) * max(1, acfg.leaves_per_search),
        slots=1,
        compile=cfg.selfplay.compile_inference,
        fp8=cfg.selfplay.fp8_inference,
    )
    started = time.perf_counter()
    try:
        result = run_anchor(
            net.evaluate,
            engine_path=acfg.engine_path,
            games=acfg.games,
            round_games=acfg.round_games,
            nodes=acfg.our_nodes,
            movetime_ms=acfg.their_movetime_ms,
            start_elo=earlier[-1] if earlier else acfg.start_elo,
            search=search_settings(cfg, for_match=True),
            seed=cfg.run.seed * 7_919 + generation,
            opening_plies=cfg.gating.opening_plies,
            max_plies=cfg.selfplay.max_plies,
            engines=acfg.engines or None,
            leaves_per_search=acfg.leaves_per_search,
            max_batch=net.max_batch,
            games_path=run_dir / "anchor" / f"gen_{generation:05d}.jsonl",
            log=lambda line: print(f"[gen {generation}] {line}", flush=True),
        )
    except (OSError, RuntimeError, ValueError) as exc:  # UciError is a RuntimeError
        print(f"[gen {generation}] anchor skipped: {exc!r}", flush=True)
        return None
    record_anchor(run_dir, generation, result)
    write_progress(run_dir)
    if logger is not None:
        logger.scalar("elo/anchored", result.elo, generation)
        logger.scalar("time/anchor_seconds", time.perf_counter() - started, generation)
    print(
        f"[gen {generation}] anchored Elo {result.elo:.0f} +/- {result.ci95:.0f} "
        f"(Stockfish UCI_Elo scale, {result.nodes} nodes/move, {result.games} games) "
        f"[{time.perf_counter() - started:.0f}s]",
        flush=True,
    )
    return result.to_dict()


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
        else:
            acfg = cfg.ladder.anchor
            if acfg.enabled:  # the final net is always worth an anchored number
                anchor_generation(cfg, run_dir, state["best_generation"], logger)
    finally:
        logger.close()
    return state
