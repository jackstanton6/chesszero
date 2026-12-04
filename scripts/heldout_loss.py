"""Held-out loss per checkpoint (Phase 2 exit criterion: "learning is visible").

Usage::

    python scripts/heldout_loss.py --config configs/tiny.yaml --generations 0-10 --holdout 10

Evaluates each checkpoint's policy and value loss on the self-play games of generation
``--holdout``. Checkpoint G is trained on self-play data up to generation G - 1, so data
from generation >= the newest checkpoint evaluated is held out for all of them. (After a
run that stopped at generation N, ``chesszero selfplay`` produces generation N's games.)

Reading the numbers: policy loss falling across generations means each net predicts the
search of a *newer* net better, i.e. the policy is improving, not just memorising. A
value loss well below ln(3) = 1.10 means the net predicts game results better than chance.
"""

from __future__ import annotations

import argparse

import torch

from chesszero.config import load_config
from chesszero.data.format import list_generation_chunks


def parse_range(text: str) -> list[int]:
    if "-" in text:
        lo, hi = text.split("-")
        return list(range(int(lo), int(hi) + 1))
    return [int(g) for g in text.split(",")]


def main() -> int:
    from chesszero.loop import run_dir_for
    from chesszero.train.checkpoint import load_checkpoint
    from chesszero.train.trainer import evaluate_on_chunks

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--generations", required=True, help="e.g. 0-10 or 0,1,5,10")
    parser.add_argument("--holdout", type=int, required=True, help="self-play generation")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_dir = run_dir_for(cfg)
    gens = parse_range(args.generations)
    if max(gens) > args.holdout:
        parser.error("checkpoints newer than --holdout were trained on that data")
    chunks = list_generation_chunks(run_dir / "selfplay" / f"gen_{args.holdout:05d}")
    if not chunks:
        parser.error(f"no self-play chunks for generation {args.holdout}")

    device = torch.device(cfg.run.device)
    print(f"held-out: self-play generation {args.holdout} ({len(chunks)} chunks)")
    print(f"{'gen':>4} {'policy':>8} {'kl':>7} {'value':>7} {'v-acc':>6} {'entropy':>8}")
    for g in gens:
        model = load_checkpoint(run_dir, g, device=device).model
        m = evaluate_on_chunks(model, chunks, device)
        print(
            f"{g:>4} {m['policy_loss']:>8.3f} {m['policy_kl']:>7.3f} {m['value_loss']:>7.3f} "
            f"{m['value_accuracy']:>6.2f} {m['policy_entropy']:>8.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
