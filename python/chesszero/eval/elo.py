"""Elo arithmetic for match results.

Elo models the expected score of A against B as ``1 / (1 + 10 ** (-(R_A - R_B) / 400))``.
Inverting it turns a match score into an Elo difference. A 55% score is about +35 Elo.
"""

from __future__ import annotations

import math


def score(wins: int, draws: int, losses: int) -> float:
    games = wins + draws + losses
    if games == 0:
        raise ValueError("no games")
    return (wins + 0.5 * draws) / games


def elo_diff(s: float) -> float:
    """Elo difference implied by score ``s`` (0 < s < 1)."""
    s = min(max(s, 1e-6), 1 - 1e-6)
    return -400 * math.log10(1 / s - 1)


def score_stderr(wins: int, draws: int, losses: int) -> float:
    """Standard error of the mean score (per-game outcomes 1, 0.5, 0)."""
    n = wins + draws + losses
    mu = score(wins, draws, losses)
    var = (wins * (1 - mu) ** 2 + draws * (0.5 - mu) ** 2 + losses * mu**2) / n
    return math.sqrt(var / n)
