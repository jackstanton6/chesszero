"""Rating ladder: Elo for every rated generation, via Ordo.

Every ``ladder.every_n_generations`` generations, the new checkpoint joins the ladder:
it plays ``games_per_pair`` games against ``opponents_per_entrant`` existing members
(the nearest in Elo, plus generation 0 and any anchor engine). All ladder games go to
one PGN file; Ordo (external program, https://github.com/michiguel/Ordo) fits ratings
to all of them at once, with generation 0 (random play) anchored at Elo 0.

Output for the app's training-progress page, ``runs/<run>/ladder/progress.json``::

    {"anchor": "gen_00000 = 0", "updated": "2026-12-03T12:00:00Z",
     "entries": [{"generation": 0, "elo": 0.0, "ci95": 0.0, "games_seen": 0,
                  "sample_game_pgn": "..."}, ...]}

Optional anchoring: ``ladder.anchor`` plays a reference engine (e.g. Stockfish with
``UCI_LimitStrength``/``UCI_Elo``) at fixed settings, so the curve can be read on a
known scale. Measurement only; those games are never training data.
"""

from __future__ import annotations

from pathlib import Path


def run_ordo(pgn: Path, ordo_path: str, out_csv: Path, anchor: str = "gen_00000") -> None:
    """Run Ordo on all ladder games, anchoring ``anchor`` at 0 (see ``ordo -h``).

    TODO(phase4)
    """
    raise NotImplementedError("phase 4: Ordo wrapper")


def write_progress_json(ratings_csv: Path, out_json: Path) -> None:
    """TODO(phase4): convert Ordo's CSV into progress.json for the app."""
    raise NotImplementedError("phase 4: progress.json")
