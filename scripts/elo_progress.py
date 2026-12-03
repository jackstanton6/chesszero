"""Elo progress of a run: table, CSV and an SVG graph (works while the run trains).

Usage::

    python scripts/elo_progress.py --config configs/small.yaml
    python scripts/elo_progress.py --run runs/tiny-v1

Reads every checkpoint's ``meta.json`` and chains the gating results into an Elo per
generation relative to generation 0 (random play = 0); see ``eval.elo.chained_elo``.
Writes ``<run>/elo.csv`` and ``<run>/elo.svg`` (open the SVG in a browser or VS Code).

The same numbers are logged live to TensorBoard (``elo/best``, ``elo/candidate``):
``tensorboard --logdir runs/<name>/tb``.

Chained gating Elo is inflated (each net only meets its predecessor) and has no real-world
scale: "+1500" does not mean FIDE 1500. The Phase 4 ladder (Ordo, many opponents) and the
Stockfish anchor turn it into honest, anchored numbers.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from chesszero.eval.elo import chained_elo
from chesszero.train.checkpoint import load_metas


def svg_chart(points: list[tuple[int, float, float, bool]], title: str) -> str:
    """A dependency-free line chart: Elo vs generation with ±2 SE error bars.
    ``points`` = (generation, elo, stderr, promoted)."""
    w, h, pad = 820, 440, 60
    gens = [p[0] for p in points]
    lo = min(p[1] - 2 * p[2] for p in points)
    hi = max(p[1] + 2 * p[2] for p in points)
    lo, hi = min(lo, 0.0), max(hi, 1.0)
    span_x = max(gens) - min(gens) or 1

    def x(g: float) -> float:
        return pad + (g - min(gens)) / span_x * (w - 2 * pad)

    def y(e: float) -> float:
        return h - pad - (e - lo) / (hi - lo) * (h - 2 * pad)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        'font-family="system-ui, sans-serif" font-size="12">',
        f'<rect width="{w}" height="{h}" fill="white"/>',
        f'<text x="{w / 2}" y="24" text-anchor="middle" font-size="15">{title}</text>',
    ]
    for i in range(6):  # horizontal grid + Elo labels
        e = lo + (hi - lo) * i / 5
        out.append(
            f'<line x1="{pad}" x2="{w - pad}" y1="{y(e):.1f}" y2="{y(e):.1f}" stroke="#ddd"/>'
            f'<text x="{pad - 8}" y="{y(e) + 4:.1f}" text-anchor="end">{e:.0f}</text>'
        )
    step = max(1, span_x // 10)
    for g in range(min(gens), max(gens) + 1, step):  # generation labels
        out.append(f'<text x="{x(g):.1f}" y="{h - pad + 18}" text-anchor="middle">{g}</text>')
    out.append(f'<text x="{w / 2}" y="{h - 12}" text-anchor="middle">generation</text>')
    out.append(
        f'<text x="16" y="{h / 2}" text-anchor="middle" transform="rotate(-90 16 {h / 2})">'
        "Elo vs gen 0 (chained gating)</text>"
    )
    best = [p for p in points if p[3]]
    if len(best) > 1:
        path = " ".join(f"{x(g):.1f},{y(e):.1f}" for g, e, _, _ in best)
        out.append(f'<polyline points="{path}" fill="none" stroke="#2563eb" stroke-width="2"/>')
    for g, e, err, promoted in points:
        color = "#2563eb" if promoted else "#9ca3af"
        out.append(
            f'<line x1="{x(g):.1f}" x2="{x(g):.1f}" y1="{y(e - 2 * err):.1f}" '
            f'y2="{y(e + 2 * err):.1f}" stroke="{color}"/>'
            f'<circle cx="{x(g):.1f}" cy="{y(e):.1f}" r="4" fill="{color}">'
            f"<title>gen {g}: {e:+.0f} ± {2 * err:.0f}"
            f"{'' if promoted else ' (rejected)'}</title></circle>"
        )
    out.append(
        f'<text x="{w - pad}" y="{pad - 8}" text-anchor="end" fill="#555">'
        "blue: promoted (line = best net) · grey: rejected · bars: ±2 SE</text>"
    )
    out.append("</svg>")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config", help="config of the run (uses run.out_dir/run.name)")
    group.add_argument("--run", help="run directory, e.g. runs/tiny-v1")
    args = parser.parse_args()
    if args.run:
        run_dir = Path(args.run)
    else:
        from chesszero.config import load_config
        from chesszero.loop import run_dir_for

        run_dir = run_dir_for(load_config(args.config))

    metas = load_metas(run_dir)
    ratings = chained_elo(metas)
    if len(ratings) < 2:
        print(f"{run_dir}: no gated generations yet")
        return 0

    rows = []
    print(f"{'gen':>4} {'elo':>7} {'+/-2SE':>6} {'vs':>4} {'W-D-L':>11} {'score':>6}  status")
    for gen in sorted(ratings):
        elo, err = ratings[gen]
        g = metas[gen].get("gating") or {}
        promoted = gen == 0 or bool(g.get("promoted"))
        wdl = f"{g['w']}-{g['d']}-{g['l']}" if "w" in g else ""
        score = f"{g['score']:.3f}" if "score" in g else ""
        status = "start" if gen == 0 else ("promoted" if promoted else "rejected")
        print(
            f"{gen:>4} {elo:>+7.0f} {2 * err:>6.0f} {str(g.get('opponent', '')):>4} "
            f"{wdl:>11} {score:>6}  {status}"
        )
        rows.append((gen, elo, err, promoted))

    best = max((r for r in rows if r[3]), key=lambda r: r[0])
    print(f"\nbest net: gen {best[0]}, {best[1]:+.0f} +/- {2 * best[2]:.0f} Elo vs gen 0")
    (run_dir / "elo.csv").write_text(
        "generation,elo,stderr,promoted\n"
        + "".join(f"{g},{e:.1f},{s:.1f},{int(p)}\n" for g, e, s, p in rows),
        encoding="utf-8",
    )
    (run_dir / "elo.svg").write_text(
        svg_chart(rows, f"{run_dir.name}: Elo vs generation 0"), encoding="utf-8"
    )
    print(f"wrote {run_dir / 'elo.csv'} and {run_dir / 'elo.svg'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
