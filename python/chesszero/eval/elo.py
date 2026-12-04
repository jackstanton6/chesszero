"""Elo arithmetic for match results (per-game and pentanomial opening-pair statistics).

Elo models the expected score of A against B as ``1 / (1 + 10 ** (-(R_A - R_B) / 400))``.
Inverting it turns a match score into an Elo difference. A 55% score is about +35 Elo.

Because matches play each random opening twice with colours swapped, outcomes within a
pair are correlated by opening advantage. :func:`pentanomial_stderr` computes the standard
error over opening-pair scores ``{0, 0.5, 1.0, 1.5, 2.0}`` (the Fishtest/Stockfish
standard), giving tighter and better-calibrated confidence intervals than treating games
as independent.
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


def pentanomial_stderr(pair_counts: tuple[int, int, int, int, int]) -> float:
    """Standard error of the mean per-game score from colour-swapped opening pairs.

    ``pair_counts`` = ``(ll, dl, dd_or_wl, wd, ww)`` corresponding to pair scores
    ``(0.0, 0.25, 0.5, 0.75, 1.0)`` per game (i.e. ``0, 0.5, 1.0, 1.5, 2.0`` over the
    2-game pair).
    """
    n_pairs = sum(pair_counts)
    if n_pairs == 0:
        raise ValueError("no opening pairs")
    xs = (0.0, 0.25, 0.5, 0.75, 1.0)
    mu = sum(c * x for c, x in zip(pair_counts, xs, strict=True)) / n_pairs
    var = sum(c * (x - mu) ** 2 for c, x in zip(pair_counts, xs, strict=True)) / n_pairs
    return math.sqrt(var / n_pairs)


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
