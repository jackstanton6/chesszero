"""Phase 3 benchmark: measure self-play throughput and update docs/FEASIBILITY.md.

Planned output, one row per (model size, batch size)::

    model   batch  evals/s  games/hour  gpu_util  cpu_util  python_overhead_%

Method: run ``SelfPlayManager`` with a randomly initialised model for ~3 minutes
after a 30 s warm-up; count network evaluations and finished games; sample GPU
utilisation with ``nvidia-smi --query-gpu=utilization.gpu --format=csv -l 1``.
Measure Python overhead as (wall time - time inside model forward - time inside Rust).

TODO(phase3)
"""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="ChessZero self-play throughput benchmark")
    parser.add_argument("--config", default="configs/small.yaml")
    parser.add_argument("--seconds", type=int, default=180)
    parser.parse_args()
    print("bench_selfplay is implemented in Phase 3 (docs/PLAN.md).", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
