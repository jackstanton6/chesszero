"""Mate-in-1 sanity check (Phase 2 exit criterion): does the search find the mate?

Usage::

    python scripts/mate_in_1.py --config configs/tiny.yaml --generation 10 [--sims 200]

Runs one ``PositionSearch`` per position of ``scripts/data/mate_in_1.fen`` with the given
checkpoint and counts how often the most-visited move delivers mate. Target: >= 90%.

What it tests: a mating move leads to a *terminal* node that the search scores exactly
(+1 for the mover), whatever the network thinks, so finding it only needs the search to
visit that move once. Failing here points at the search plumbing (terminal scoring,
perspective, FPU) or at a policy so confident elsewhere that the mate is never tried.
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import torch

from chesszero import _core
from chesszero.config import load_config
from chesszero.inference import InferenceNet
from chesszero.model.base import ChessNet
from chesszero.selfplay.driver import inference_dtype

SUITE = Path(__file__).parent / "data" / "mate_in_1.fen"


def load_suite(path: Path = SUITE) -> list[tuple[str, set[str]]]:
    suite = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            fen, mates = line.split(";")
            suite.append((fen.strip(), set(mates.split())))
    return suite


def run_suite(
    model: ChessNet,
    fens: list[str],
    sims: int,
    search: dict,
    device: torch.device,
    dtype: torch.dtype | None = None,
) -> list[dict]:
    """Search every FEN with ``model``; return ``PositionSearch.results()``."""
    ps = _core.PositionSearch(fens, sims, **search)
    net = InferenceNet(model, device, dtype, max_batch=max(1, len(fens)), slots=1)
    while True:
        pieces, meta = ps.prepare_batch()
        if len(pieces) == 0:
            return ps.results()
        ps.apply_batch(*net.evaluate(pieces, meta))


def main() -> int:
    from chesszero.loop import run_dir_for
    from chesszero.train.checkpoint import load_checkpoint

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--generation", type=int, required=True)
    parser.add_argument("--sims", type=int, default=200)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg.run.device)
    model = load_checkpoint(run_dir_for(cfg), args.generation, device=device).model
    search = {
        k: v
        for k, v in dataclasses.asdict(cfg.search).items()
        if not k.startswith("dirichlet")  # PositionSearch never adds noise
    }
    suite = load_suite()
    dtype = inference_dtype(cfg, device)
    results = run_suite(model, [f for f, _ in suite], args.sims, search, device, dtype)
    found = 0
    for (fen, mates), r in zip(suite, results, strict=True):
        if r["best_move"] in mates:
            found += 1
        else:
            print(f"  missed: {fen}  played {r['best_move']}, mate {sorted(mates)}")
    pct = 100 * found / len(suite)
    print(f"gen {args.generation}, {args.sims} sims: {found}/{len(suite)} mates found ({pct:.0f}%)")
    return 0 if pct >= 90 else 1


if __name__ == "__main__":
    raise SystemExit(main())
