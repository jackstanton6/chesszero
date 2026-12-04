"""Phase 3 benchmark: self-play throughput per model size and batch size.

Usage::

    python scripts/bench_selfplay.py                               # tiny, small, medium
    python scripts/bench_selfplay.py --configs configs/small.yaml --batches 512 1024
    python scripts/bench_selfplay.py --checkpoint runs/tiny-v1 10  # a trained net

One row per (config, batch): network evaluations per second, games per hour, simulations
per move actually searched (tree reuse excluded), GPU and CPU utilisation, and where the
wall time went inside the pipeline (``chesszero.inference.pipelined``):

- ``gpu``: GPU busy time (CUDA events around every batch) / wall clock. Near 100% means
  the network is the bottleneck, which is where we want it.
- ``rust``: ``apply_batch`` + ``prepare_batch`` (MCTS, all cores, GIL released) / wall.
- ``py``: the rest of the CPU thread's time: staging, kernel launches and glue, *including*
  time blocked in launches once the GPU queue is full. Design B (Rust drives ONNX
  Runtime) could only win back the part of it that is not GPU-bound, i.e. at most
  ``100 - gpu`` percent.
- ``gpu%`` (nvidia-smi) is the driver's sampled utilisation, for comparison.

"batch" is the per-manager batch; two managers run pipelined, so
``concurrent_games = 2 * batch``. Each measurement follows a warm-up run (compilation,
filling the trees). A randomly initialised net plays odd games, so ``games/h`` is also
projected for ``--plies`` plies per game at the measured simulations per move.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import torch

from chesszero.config import load_config
from chesszero.model import build_model
from chesszero.selfplay.driver import run_selfplay_generation


class GpuSampler:
    """Polls ``nvidia-smi`` for utilisation (%) and memory (MiB) in a thread."""

    def __init__(self, interval_ms: int = 500) -> None:
        self.samples: list[tuple[float, float]] = []
        self._proc = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
                f"-lms={interval_ms}",
            ],
            stdout=subprocess.PIPE,
            text=True,
        )
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self) -> None:
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            try:
                util, mem = (float(x) for x in line.split(","))
                self.samples.append((util, mem))
            except ValueError:
                pass

    def stop(self) -> tuple[float, float]:
        self._proc.terminate()
        self._thread.join(timeout=2)
        if not self.samples:
            return float("nan"), float("nan")
        return (
            sum(u for u, _ in self.samples) / len(self.samples),
            max(m for _, m in self.samples),
        )


def run_for(cfg, model, seconds: float, timings: dict | None = None):  # noqa: ANN001, ANN201
    deadline = time.perf_counter() + seconds
    with tempfile.TemporaryDirectory() as d:
        return run_selfplay_generation(
            cfg,
            0,
            model,
            Path(d),
            progress_every_s=1e9,
            should_stop=lambda: time.perf_counter() > deadline,
            timings=timings,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["configs/tiny.yaml", "configs/small.yaml", "configs/medium.yaml"],
    )
    parser.add_argument("--batches", nargs="+", type=int, default=[256, 512, 1024])
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--warmup", type=float, default=25)
    parser.add_argument("--plies", type=float, default=90, help="for projected games/h")
    parser.add_argument(
        "--checkpoint",
        nargs=2,
        metavar=("RUN_DIR", "GEN"),
        help="benchmark a trained checkpoint (its config) instead of random nets",
    )
    args = parser.parse_args()

    cores = os.cpu_count() or 1
    header = (
        f"{'model':8} {'batch':>5} {'evals/s':>8} {'games/h':>8} {'proj g/h':>8} "
        f"{'sims/mv':>7} {'gpu%':>5} {'vram':>6} {'cpu%':>5} {'gpu':>5} {'rust':>5} {'py':>5}"
    )
    print(header)
    configs = args.configs if not args.checkpoint else [None]
    for config_path in configs:
        if args.checkpoint:
            from chesszero.train.checkpoint import load_checkpoint

            run_dir, gen = Path(args.checkpoint[0]), int(args.checkpoint[1])
            cfg = load_config(run_dir / "config.yaml")
            model = load_checkpoint(run_dir, gen, device="cuda").model
            name = f"{run_dir.name}@{gen}"
        else:
            cfg = load_config(config_path)
            torch.manual_seed(0)
            model = build_model(cfg.model).cuda()
            # Random, non-zero heads: a zero-initialised net plays degenerate games.
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(0.02 * torch.randn_like(p))
            name = Path(config_path).stem
        cfg.run.device = "cuda"
        cfg.selfplay.games_per_generation = 10**9
        for batch in args.batches:
            cfg.selfplay.concurrent_games = 2 * batch
            run_for(cfg, model, args.warmup)
            timings: dict[str, float] = {}
            gpu = GpuSampler()
            cpu0, wall0 = time.process_time(), time.perf_counter()
            stats = run_for(cfg, model, args.seconds, timings)
            wall = time.perf_counter() - wall0
            cpu = 100 * (time.process_time() - cpu0) / wall / cores
            util, vram = gpu.stop()
            evals = stats.positions_evaluated / wall
            sims_per_move = stats.fresh_sims / max(stats.searches, 1)
            projected = 3600 * evals / (sims_per_move * args.plies)
            share = {k: 100 * v / wall for k, v in timings.items()}
            rust = share.get("apply", 0) + share.get("prepare", 0)
            print(
                f"{name:8} {batch:>5} {evals:>8.0f} {3600 * stats.games / wall:>8.0f} "
                f"{projected:>8.0f} {sims_per_move:>7.1f} {util:>5.0f} {vram:>5.0f}M "
                f"{cpu:>5.0f} {share.get('gpu', 0):>5.0f} {rust:>5.0f} "
                f"{max(0.0, 100 - rust - share.get('wait', 0)):>5.0f}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
