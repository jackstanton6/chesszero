"""Command-line entry point: ``chesszero <command> --config configs/<name>.yaml``.

Commands map one-to-one onto the loop in docs/ARCHITECTURE.md:

- ``selfplay``  generate one generation of games with the current best net
- ``train``     train on the replay window, write the next checkpoint
- ``gate``      play candidate vs best, promote if it wins enough
- ``loop``      repeat selfplay -> train -> gate (resumable; stops cleanly on a PAUSE file)
- ``ladder``    rate checkpoints with Ordo, write progress.json for the app
- ``export``    write safetensors + config.json + ONNX for a generation
- ``check-config``  load and print a config (useful after editing YAML)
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


def _not_yet(phase: int, what: str) -> Callable[[argparse.Namespace], int]:
    def run(args: argparse.Namespace) -> int:
        print(f"`{what}` is implemented in Phase {phase} (see docs/PLAN.md).", file=sys.stderr)
        return 2

    return run


COMMANDS: dict[str, tuple[Callable[[argparse.Namespace], int], str]] = {
    "check-config": (_cmd_check_config, "load and print a config"),
    "selfplay": (_not_yet(2, "selfplay"), "generate one generation of self-play games"),
    "train": (_not_yet(2, "train"), "train the next generation"),
    "gate": (_not_yet(2, "gate"), "candidate vs best gating match"),
    "loop": (_not_yet(2, "loop"), "run selfplay -> train -> gate repeatedly"),
    "ladder": (_not_yet(4, "ladder"), "rate checkpoints (Ordo) and write progress.json"),
    "export": (_not_yet(6, "export"), "export a generation to safetensors/ONNX"),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="chesszero", description="ChessZero command line")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_text) in COMMANDS.items():
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--config", required=True, help="path to a YAML file in configs/")
        if name in {"export", "gate"}:
            p.add_argument("--generation", type=int, help="generation number (default: latest)")
    args = parser.parse_args(argv)
    return COMMANDS[args.command][0](args)


if __name__ == "__main__":
    raise SystemExit(main())
