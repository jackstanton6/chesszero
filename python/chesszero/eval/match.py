"""Play matches between two networks (used by gating and the ladder).

Each pairing plays openings in pairs with colours swapped, starting after a few random
plies (seeded), so neither side benefits from a lucky opening. No Dirichlet noise,
temperature 0 after the opening, a fixed simulation budget for both sides. Games are
written as PGN (we write PGN ourselves; python-chess is GPL and must not be a
dependency).

Implementation note: matches reuse the ``SelfPlayManager`` batching with two networks:
each game's side to move decides which model evaluates its leaf, so each batch is split
in two, one per model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class MatchResult:
    wins: int
    draws: int
    losses: int
    pgn_path: Path | None = None


def play_match(model_a: Path, model_b: Path, games: int, sims: int, seed: int) -> MatchResult:
    """Play ``games`` games (even number) between two checkpoints. Result is from A's view.

    TODO(phase2)
    """
    raise NotImplementedError("phase 2: match play")
