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


def elo_stderr(wins: int, draws: int, losses: int) -> float:
    """Standard error of :func:`elo_diff` for a match result (delta method: the score's
    standard error times the slope of the Elo curve at that score)."""
    s = min(max(score(wins, draws, losses), 1e-3), 1 - 1e-3)
    slope = 400 / (math.log(10) * s * (1 - s))
    return slope * score_stderr(wins, draws, losses)


def chained_elo(metas: dict[int, dict]) -> dict[int, tuple[float, float]]:
    """Elo of every gated checkpoint relative to generation 0 (= 0), by chaining gating
    matches: a candidate's Elo is its opponent's Elo plus the difference its match score
    implies. Returns ``{generation: (elo, stderr)}``; errors add up along the chain.

    ``metas`` maps generation -> checkpoint ``meta.json`` contents (with a ``gating``
    entry ``{"opponent", "w", "d", "l"}`` for every candidate that was gated).

    Caveat: chained self-play Elo is *inflated*. Each net is measured only against its
    immediate predecessor, which it was trained to beat, and small edges compound along
    the chain. Leela's numbers show it can overstate real progress severalfold. It is a
    good "is it still improving?" signal; for honest numbers use the rating ladder (many
    opponents, Ordo) and the Stockfish anchor (real-world scale), both Phase 4.
    """
    ratings: dict[int, tuple[float, float]] = {0: (0.0, 0.0)}
    for gen in sorted(metas):
        g = metas[gen].get("gating") or {}
        opponent = g.get("opponent")
        if gen == 0 or opponent not in ratings or "w" not in g:
            continue
        base, base_err = ratings[opponent]
        wins, draws, losses = g["w"], g["d"], g["l"]
        ratings[gen] = (
            base + elo_diff(score(wins, draws, losses)),
            math.hypot(base_err, elo_stderr(wins, draws, losses)),
        )
    return ratings
