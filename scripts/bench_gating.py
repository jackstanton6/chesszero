"""Time a gating match between two checkpoints under different match settings.

Usage::

    python scripts/bench_gating.py --config configs/small.yaml --a 16 --b 15 \
        --variant sims=400 --variant sims=200 --variant sims=200,resign=-0.95

Each ``--variant`` is a comma-separated list of overrides of the run's gating settings:
``sims``, ``games``, ``round_games``, ``resign`` (adjudication threshold, W - L of the
side to move), ``concurrency`` and ``leaves`` (``search.max_leaves_per_tree``: leaves one
game may add to each batch); ``nostop=1`` plays every game. Every variant uses the run's
real early-stop rule
(``eval.gating.decide_early``) and prints wall time, games played and the result, so the
cost of a gating decision can be compared directly. The first variant also pays for
``torch.compile`` warm-up: run a throwaway variant first, or compare later ones.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace

import torch

from chesszero.config import load_config
from chesszero.eval.elo import elo_diff
from chesszero.eval.gating import decide_early, effective_gating_cfg
from chesszero.eval.match import MatchResult, play_match
from chesszero.loop import run_dir_for, search_settings
from chesszero.selfplay.driver import inference_dtype
from chesszero.train.checkpoint import load_checkpoint


def parse_variant(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in filter(None, text.split(",")):
        key, value = item.split("=")
        out[key.strip()] = float(value)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--a", type=int, required=True, help="candidate generation")
    parser.add_argument("--b", type=int, required=True, help="opponent generation")
    parser.add_argument("--variant", action="append", default=[])
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_dir = run_dir_for(cfg)
    device = torch.device(cfg.run.device)
    dtype = inference_dtype(cfg, device)
    a = load_checkpoint(run_dir, args.a, device=device).model
    b = load_checkpoint(run_dir, args.b, device=device).model
    gcfg = effective_gating_cfg(cfg.gating, args.a)

    header = f"{'variant':<34} {'secs':>6} {'games':>5} {'W-D-L':>10} {'score':>6} {'elo':>5}"
    print(header + "  verdict")
    for text in args.variant or [""]:
        v = parse_variant(text)
        g = replace(
            gcfg,
            sims=int(v.get("sims", gcfg.sims)),
            games=int(v.get("games", gcfg.games)),
            round_games=int(v.get("round_games", gcfg.round_games)),
        )

        def decide(res: MatchResult, g=g) -> bool | None:
            return decide_early(g, res.wins, res.draws, res.losses, stderr=res.stderr)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = play_match(
            a,
            b,
            games=g.games,
            sims=g.sims,
            seed=args.seed,
            device=device,
            dtype=dtype,
            compile=cfg.selfplay.compile_inference,
            fp8=cfg.selfplay.fp8_inference,
            opening_plies=g.opening_plies,
            max_plies=cfg.selfplay.max_plies,
            concurrency=int(v.get("concurrency", cfg.selfplay.concurrent_games)),
            search={
                **search_settings(cfg, for_match=True),
                **({"max_leaves_per_tree": int(v["leaves"])} if "leaves" in v else {}),
            },
            round_games=g.round_games,
            decide_result=None if v.get("nostop") else decide,
            resign_threshold=v.get("resign"),
        )
        secs = time.perf_counter() - t0
        verdict = {True: "pass", False: "fail", None: "full"}[r.decided_early]
        print(
            f"{text or '(run settings)':<34} {secs:>6.0f} {r.games:>5} "
            f"{f'{r.wins}-{r.draws}-{r.losses}':>10} {r.score:>6.3f} {elo_diff(r.score):>+5.0f}"
            f"  {verdict}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
