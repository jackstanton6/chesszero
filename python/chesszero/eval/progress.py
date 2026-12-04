"""A run's ratings on two scales, kept in ``runs/<run>/progress.json`` (ARCHITECTURE §13.4).

1. **Self-play Elo** (``entries``): every match the run's own networks played (gating, plus
   ladder games when ``chesszero ladder`` has run), fitted jointly by maximum likelihood
   (``eval.rating``) with the run's first generation at 0. It shows *progress*, but it is
   a private scale and inflated: networks that only meet their own family learn to beat
   each other's particular habits, and every promotion passed a noisy filter. With
   gating alone each net met one opponent, so this equals the old chained gating Elo.
2. **Anchored Elo** (``anchored``): generations that played Stockfish at known
   ``UCI_Elo`` levels (``eval.anchor``), on Stockfish's scale (CCRL Blitz), at a stated
   search budget. This is the number to compare with other engines; no scale maps
   exactly onto human (FIDE / Lichess / Chess.com) ratings.

Files: ``anchor/results.json`` (``{generation: AnchorResult}``) and
``ladder/pairs.json`` (a list of ``{"a", "b", "w", "d", "l"}`` from ``a``'s view).
"""

from __future__ import annotations

import datetime as _dt
import json
import os
from pathlib import Path
from typing import Any

from chesszero.eval.anchor import AnchorResult
from chesszero.eval.rating import (
    Pairing,
    connected_to,
    fit_ratings,
    gating_pairings,
    player_name,
)
from chesszero.train.checkpoint import load_metas

ANCHOR_SCALE = "Stockfish UCI_Elo (CCRL Blitz)"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def anchor_results(run_dir: Path) -> dict[int, dict[str, Any]]:
    raw = _read_json(Path(run_dir) / "anchor" / "results.json", {})
    return {int(gen): r for gen, r in raw.items()}


def record_anchor(run_dir: Path, generation: int, result: AnchorResult) -> None:
    results = anchor_results(run_dir)
    results[generation] = result.to_dict()
    _write_json(
        Path(run_dir) / "anchor" / "results.json",
        {str(g): r for g, r in sorted(results.items())},
    )


def ladder_pairings(run_dir: Path) -> list[Pairing]:
    raw = _read_json(Path(run_dir) / "ladder" / "pairs.json", [])
    return [Pairing(p["a"], p["b"], p["w"], p["d"], p["l"]) for p in raw]


def record_ladder_pair(run_dir: Path, a: int, b: int, w: int, d: int, losses: int) -> None:
    path = Path(run_dir) / "ladder" / "pairs.json"
    raw = _read_json(path, [])
    raw.append({"a": player_name(a), "b": player_name(b), "w": w, "d": d, "l": losses})
    _write_json(path, raw)


def self_play_ratings(
    run_dir: Path, metas: dict[int, dict[str, Any]] | None = None
) -> dict[int, tuple[float, float]]:
    """``{generation: (elo, ci95)}`` from every gating and ladder game, first generation
    of the run = 0. Empty when no games were played yet."""
    metas = load_metas(run_dir) if metas is None else metas
    pairings = gating_pairings(metas) + ladder_pairings(run_dir)
    if not pairings or not metas:
        return {}
    first = player_name(min(metas))
    # Rate what is linked to the first generation; a stray disconnected pair is left out
    # rather than discarding every rating.
    pairings = connected_to(pairings, first)
    if not pairings:
        return {}
    fit = fit_ratings(pairings, {first: 0.0})
    return {int(name[4:]): (r.elo, r.ci95) for name, r in fit.items() if name.startswith("gen_")}


def write_progress(run_dir: Path) -> dict[str, Any]:
    """Rebuild ``runs/<run>/progress.json`` from everything recorded so far."""
    run_dir = Path(run_dir)
    metas = load_metas(run_dir)
    ratings = self_play_ratings(run_dir, metas)
    entries = [
        {
            "generation": gen,
            "elo": round(elo, 1),
            "ci95": round(ci95, 1),
            "games_seen": int(metas.get(gen, {}).get("games_total", 0)),
        }
        for gen, (elo, ci95) in sorted(ratings.items())
    ]
    anchored = [{"generation": gen, **r} for gen, r in sorted(anchor_results(run_dir).items())]
    first = min(metas) if metas else 0
    payload: dict[str, Any] = {
        "version": 2,
        "updated": _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "anchor": f"{player_name(first)} = 0",
        "entries": entries,
        "anchored_scale": ANCHOR_SCALE,
        "anchored": anchored,
    }
    _write_json(run_dir / "progress.json", payload)
    return payload
