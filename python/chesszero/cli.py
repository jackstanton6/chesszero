"""Command-line entry point: ``chesszero <command> --config configs/<name>.yaml``.

Commands map one-to-one onto the loop in docs/ARCHITECTURE.md:

- ``loop``      repeat selfplay -> train -> gate (resumable; stops cleanly on a PAUSE file)
- ``selfplay``  run the self-play stage of the current generation (if that is next)
- ``train``     run the training stage (if that is next)
- ``gate``      run the gating stage (if that is next)
- ``match``     play two checkpoints of a run against each other
- ``ladder``    rate checkpoints against each other (self-play Elo), write progress.json
- ``anchor``    rate a checkpoint against Stockfish (Elo on an external scale)
- ``bootstrap`` start a run (e.g. a bigger net) from another run's self-play games
- ``export``    write ONNX + config.json + meta.json for the desktop app (``models/<run>``)
- ``check-config``  load and print a config (useful after editing YAML)

The single-stage commands advance ``state.json`` exactly like ``loop`` does, so you can
mix them freely: ``chesszero selfplay`` then ``chesszero loop`` picks up at training.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable

from chesszero.config import load_config


def _cmd_check_config(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    print(json.dumps(cfg.to_dict(), indent=2))
    return 0


def _check_device(device: str) -> bool:
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        print("config says device: cuda, but CUDA is not available", file=sys.stderr)
        return False
    return True


def _cmd_loop(args: argparse.Namespace) -> int:
    from chesszero.loop import run_loop

    cfg = load_config(args.config)
    if not _check_device(cfg.run.device):
        return 2
    state = run_loop(cfg, max_generations=args.generations)
    print(f"state: {state}")
    return 0


def _stage_command(stage: str) -> Callable[[argparse.Namespace], int]:
    def run(args: argparse.Namespace) -> int:
        from chesszero.loop import ensure_initialised, run_dir_for, run_stage
        from chesszero.metrics import make_logger

        cfg = load_config(args.config)
        if not _check_device(cfg.run.device):
            return 2
        run_dir = run_dir_for(cfg)
        state = ensure_initialised(cfg, run_dir)
        if state["stage"] != stage:
            print(
                f"next stage of generation {state['generation']} is {state['stage']!r}, "
                f"not {stage!r} (see {run_dir / 'state.json'})",
                file=sys.stderr,
            )
            return 2
        logger = make_logger(cfg.run.logging, run_dir / "tb")
        try:
            state, _ = run_stage(cfg, run_dir, state, logger)
        finally:
            logger.close()
        print(f"state: {state}")
        return 0

    return run


def _cmd_match(args: argparse.Namespace) -> int:
    import torch

    from chesszero.eval.elo import elo_diff, score_stderr
    from chesszero.eval.match import play_match
    from chesszero.loop import run_dir_for, search_settings
    from chesszero.selfplay.driver import inference_dtype
    from chesszero.train.checkpoint import load_checkpoint

    cfg = load_config(args.config)
    if not _check_device(cfg.run.device):
        return 2
    run_dir = run_dir_for(cfg)
    device = torch.device(cfg.run.device)
    a = load_checkpoint(run_dir, args.a, device=device).model
    b = load_checkpoint(run_dir, args.b, device=device).model
    sims = args.sims or cfg.gating.sims
    r = play_match(
        a,
        b,
        games=args.games,
        sims=sims,
        seed=args.seed,
        device=device,
        dtype=inference_dtype(cfg, device),
        compile=cfg.selfplay.compile_inference,
        fp8=cfg.selfplay.fp8_inference,
        opening_plies=cfg.gating.opening_plies,
        max_plies=cfg.selfplay.max_plies,
        concurrency=cfg.selfplay.concurrent_games,
        search=search_settings(cfg, for_match=True),
        pgn_path=run_dir / "matches" / f"gen{args.a}_vs_gen{args.b}.pgn",
        name_a=f"gen {args.a}",
        name_b=f"gen {args.b}",
    )
    se = score_stderr(r.wins, r.draws, r.losses)
    print(
        f"gen {args.a} vs gen {args.b}, {r.games} games at {sims} sims: "
        f"+{r.wins} ={r.draws} -{r.losses}, score {100 * r.score:.1f}% "
        f"(+/- {200 * se:.1f}% at 95%), {elo_diff(r.score):+.0f} Elo; "
        f"white won {r.white_wins}, black won {r.black_wins}"
    )
    print(f"PGN: {r.pgn_path}")
    return 0


def _cmd_ladder(args: argparse.Namespace) -> int:
    from chesszero.eval.ladder import run_ladder
    from chesszero.loop import run_dir_for

    cfg = load_config(args.config)
    if not _check_device(cfg.run.device):
        return 2
    run_dir = run_dir_for(cfg)
    payload = run_ladder(cfg, run_dir)
    print(f"wrote {run_dir / 'progress.json'} ({len(payload['entries'])} rated generations)")
    return 0


def _cmd_anchor(args: argparse.Namespace) -> int:
    from dataclasses import replace

    from chesszero.loop import anchor_generation, run_dir_for
    from chesszero.train.checkpoint import load_metas, read_state

    cfg = load_config(args.config)
    if not _check_device(cfg.run.device):
        return 2
    acfg = cfg.ladder.anchor
    overrides = {
        k: v
        for k, v in {
            "engine_path": args.engine,
            "games": args.games,
            "our_nodes": args.nodes,
            "their_movetime_ms": args.movetime,
        }.items()
        if v is not None
    }
    cfg = replace(cfg, ladder=replace(cfg.ladder, anchor=replace(acfg, **overrides)))
    run_dir = run_dir_for(cfg)
    gen = args.generation
    if gen is None:
        state = read_state(run_dir)
        gen = state["best_generation"] if state else max(load_metas(run_dir), default=None)
    if gen is None:
        print(f"no checkpoints in {run_dir}", file=sys.stderr)
        return 2
    result = anchor_generation(cfg, run_dir, gen, force=args.force)
    if result is None:
        return 1
    print(f"wrote {run_dir / 'anchor' / 'results.json'} and {run_dir / 'progress.json'}")
    return 0


def _cmd_bootstrap(args: argparse.Namespace) -> int:
    from pathlib import Path

    from chesszero.bootstrap import bootstrap_run
    from chesszero.loop import run_dir_for
    from chesszero.metrics import make_logger

    cfg = load_config(args.config)
    if not _check_device(cfg.run.device):
        return 2
    run_dir = run_dir_for(cfg)
    logger = make_logger(cfg.run.logging, run_dir / "tb")
    try:
        meta = bootstrap_run(
            cfg, run_dir, Path(args.source), passes=args.passes, steps=args.steps, logger=logger
        )
    except (FileExistsError, FileNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 2
    finally:
        logger.close()
    print(
        f"{run_dir}: generation {meta['generation']} ready for self-play "
        f"({meta['games_total']} games of history); start it with `chesszero loop`"
    )
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    """Export generations to ``models/<run>/gen_XXXXX`` for the desktop app."""
    import shutil
    from pathlib import Path

    from chesszero.export.onnx_export import export_generation
    from chesszero.loop import run_dir_for
    from chesszero.train.checkpoint import load_metas

    cfg = load_config(args.config)
    run_dir = run_dir_for(cfg)
    complete = sorted(load_metas(run_dir))
    if not complete:
        print(f"no finished checkpoints in {run_dir / 'checkpoints'}", file=sys.stderr)
        return 2
    models_dir = Path(args.out) if args.out else Path("models") / cfg.run.name
    if args.all:
        wanted = complete
    elif args.generation is not None:
        if args.generation not in complete:
            print(f"generation {args.generation} has no finished checkpoint", file=sys.stderr)
            return 2
        wanted = [args.generation]
    else:
        wanted = complete[-1:]
    for gen in wanted:
        target = models_dir / f"gen_{gen:05d}"
        if args.all and not args.force and (target / "meta.json").exists():
            continue  # already exported; --force redoes it
        export_generation(run_dir, gen, models_dir, fp16=args.fp16)
        print(f"exported generation {gen} -> {target} (verified against PyTorch)")
    progress = run_dir / "progress.json"
    if not progress.exists():
        progress = run_dir / "ladder" / "progress.json"  # written by older versions
    if progress.exists():
        shutil.copyfile(progress, models_dir / "progress.json")
        print(f"copied {progress} -> {models_dir / 'progress.json'}")
    return 0


COMMANDS: dict[str, tuple[Callable[[argparse.Namespace], int], str]] = {
    "check-config": (_cmd_check_config, "load and print a config"),
    "loop": (_cmd_loop, "run selfplay -> train -> gate repeatedly"),
    "selfplay": (_stage_command("selfplay"), "run the self-play stage if it is next"),
    "train": (_stage_command("train"), "run the training stage if it is next"),
    "gate": (_stage_command("gate"), "run the gating stage if it is next"),
    "match": (_cmd_match, "play two checkpoints against each other"),
    "ladder": (_cmd_ladder, "rate checkpoints against each other, write progress.json"),
    "anchor": (_cmd_anchor, "rate a checkpoint against Stockfish UCI_Elo levels"),
    "bootstrap": (_cmd_bootstrap, "start a new run from another run's self-play games"),
    "export": (_cmd_export, "export generations to ONNX for the desktop app"),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="chesszero", description="ChessZero command line")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_text) in COMMANDS.items():
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--config", required=True, help="path to a YAML file in configs/")
        if name == "export":
            p.add_argument("--generation", type=int, help="generation number (default: latest)")
            p.add_argument("--all", action="store_true", help="every generation not yet exported")
            p.add_argument("--force", action="store_true", help="with --all: redo exported ones")
            p.add_argument("--fp16", action="store_true", help="also write model.fp16.onnx")
            p.add_argument("--out", help="output folder (default: models/<run.name>)")
        if name == "loop":
            p.add_argument(
                "--generations", type=int, help="stop at this generation (default: max_generations)"
            )
        if name == "match":
            p.add_argument("--a", type=int, required=True, help="generation of player A")
            p.add_argument("--b", type=int, required=True, help="generation of player B")
            p.add_argument("--games", type=int, default=200)
            p.add_argument("--sims", type=int, help="default: gating.sims")
            p.add_argument("--seed", type=int, default=12345)
        if name == "bootstrap":
            p.add_argument("--source", required=True, help="run directory, e.g. runs/small-v2")
            p.add_argument("--passes", type=float, default=4.0, help="passes over the window")
            p.add_argument("--steps", type=int, help="training steps (overrides --passes)")
        if name == "anchor":
            p.add_argument("--generation", type=int, help="default: the best net")
            p.add_argument("--engine", help="Stockfish binary (default: ladder.anchor)")
            p.add_argument("--games", type=int, help="default: ladder.anchor.games")
            p.add_argument("--nodes", type=int, help="our nodes per move (default: 800)")
            p.add_argument("--movetime", type=int, help="Stockfish ms per move")
            p.add_argument("--force", action="store_true", help="re-rate an anchored net")
    args = parser.parse_args(argv)
    return COMMANDS[args.command][0](args)


if __name__ == "__main__":
    raise SystemExit(main())
