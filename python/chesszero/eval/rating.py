"""Maximum-likelihood Elo ratings from match results (our own Ordo / BayesElo).

The Elo model says player A scores ``E = 1 / (1 + 10 ** (-(r_A - r_B) / 400))`` against B
on average. Given many results between many players, the *maximum-likelihood* ratings are
the ones that make the observed scores most probable. Unlike chaining one match onto the
next (``eval.elo.chained_elo``), a joint fit uses every game at once, so a player who met
several opponents is pinned down by all of them, and errors do not pile up along a chain.

Details:

- A draw counts as half a win and half a loss (the "binomial" treatment Ordo uses by
  default). That is all the Elo formula can express; draw *rates* are a separate model.
- Ratings are only defined up to a constant, so some players are **anchors** with a fixed
  rating: generation 0 = 0 for the self-play scale, or Stockfish's ``UCI_Elo`` levels
  for the external scale (``eval.anchor``).
- A 100% (or 0%) score has no finite maximum-likelihood rating. Like BayesElo we add a
  weak prior: ``prior_draws`` virtual draws to every pairing that has games, which pulls
  extreme scores in a little and keeps the fit finite.
- Standard errors come from the curvature of the log-likelihood at the optimum (the
  observed Fisher information): a sharply peaked likelihood means a precise rating.

The fit is Newton's method on the log-likelihood, which is concave in the free ratings,
so it converges to the single optimum in a handful of iterations.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

K = math.log(10) / 400
"""d(log-odds)/d(Elo): the logistic slope of the Elo curve."""


@dataclass(frozen=True)
class Pairing:
    """Results of ``a`` against ``b`` (from ``a``'s point of view)."""

    a: str
    b: str
    wins: float
    draws: float
    losses: float

    @property
    def games(self) -> float:
        return self.wins + self.draws + self.losses


@dataclass(frozen=True)
class Rating:
    elo: float
    stderr: float  # 0 for anchors
    games: float

    @property
    def ci95(self) -> float:
        return 1.96 * self.stderr


def fit_ratings(
    pairings: Iterable[Pairing],
    anchors: Mapping[str, float] | None = None,
    *,
    prior_draws: float = 1.0,
    max_iter: int = 100,
) -> dict[str, Rating]:
    """Maximum-likelihood Elo of every player in ``pairings``.

    ``anchors`` fixes some players' ratings; with none, the first player seen is fixed at
    0. Every connected group of players needs at least one anchor (raises ValueError
    otherwise: their ratings relative to the rest would be arbitrary).
    """
    # Merge repeated pairings (stored as points/games for the alphabetically first name).
    totals: dict[tuple[str, str], list[float]] = {}
    order: list[str] = []
    for p in pairings:
        if p.games <= 0 or p.a == p.b:
            continue
        for name in (p.a, p.b):
            if name not in order:
                order.append(name)
        key, flip = ((p.a, p.b), False) if p.a < p.b else ((p.b, p.a), True)
        w, d, lost = (p.losses, p.draws, p.wins) if flip else (p.wins, p.draws, p.losses)
        acc = totals.setdefault(key, [0.0, 0.0])
        acc[0] += w + 0.5 * d
        acc[1] += w + d + lost
    if not order:
        return {}
    fixed = {n: float(e) for n, e in anchors.items()} if anchors else {order[0]: 0.0}
    _check_connected(order, totals, fixed)

    free = [n for n in order if n not in fixed]
    index = {n: i for i, n in enumerate(free)}
    games = dict.fromkeys(order, 0.0)
    for (a, b), (_, n) in totals.items():
        games[a] += n
        games[b] += n
    pts = {k: v[0] + 0.5 * prior_draws for k, v in totals.items()}
    num = {k: v[1] + prior_draws for k, v in totals.items()}

    # Free players start at the mean anchor, so the first Newton step is sensible.
    start = sum(fixed.values()) / len(fixed)
    ratings = {n: fixed.get(n, start) for n in order}
    cov = np.zeros((0, 0))
    if free:
        for _ in range(max_iter):
            grad, hess = _grad_hess(ratings, pts, num, index)
            step = np.clip(np.linalg.solve(hess, -grad) / K, -400.0, 400.0)  # Elo, damped
            for n, i in index.items():
                ratings[n] += float(step[i])
            if float(np.max(np.abs(step))) < 1e-6:
                break
        else:
            warnings.warn(f"Elo fit did not converge in {max_iter} iterations", stacklevel=2)
        _, hess = _grad_hess(ratings, pts, num, index)
        cov = np.linalg.inv(-hess) / K**2  # Elo^2

    return {
        n: Rating(
            ratings[n],
            math.sqrt(max(float(cov[index[n], index[n]]), 0.0)) if n in index else 0.0,
            games[n],
        )
        for n in order
    }


def _grad_hess(
    ratings: Mapping[str, float],
    pts: Mapping[tuple[str, str], float],
    num: Mapping[tuple[str, str], float],
    index: Mapping[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Gradient and Hessian of the log-likelihood in log-odds units (rating * K)."""
    m = len(index)
    grad = np.zeros(m)
    hess = np.zeros((m, m))
    for (a, b), s in pts.items():
        n = num[(a, b)]
        x = max(-50.0, min(50.0, K * (ratings[a] - ratings[b])))  # no overflow at extremes
        e = 1.0 / (1.0 + math.exp(-x))
        g = s - n * e  # d LL / d(log-odds of a over b)
        h = n * e * (1.0 - e)
        ia, ib = index.get(a), index.get(b)
        if ia is not None:
            grad[ia] += g
            hess[ia, ia] -= h
        if ib is not None:
            grad[ib] -= g
            hess[ib, ib] -= h
        if ia is not None and ib is not None:
            hess[ia, ib] += h
            hess[ib, ia] += h
    return grad, hess


def _check_connected(
    order: list[str], totals: Mapping[tuple[str, str], object], anchors: Mapping[str, float]
) -> None:
    """Raise ValueError if some group of players has no path to an anchor."""
    neighbours: dict[str, set[str]] = {n: set() for n in order}
    for a, b in totals:
        neighbours[a].add(b)
        neighbours[b].add(a)
    seen = {n for n in anchors if n in neighbours}
    stack = list(seen)
    while stack:
        for m in neighbours[stack.pop()]:
            if m not in seen:
                seen.add(m)
                stack.append(m)
    lost = [n for n in order if n not in seen]
    if lost:
        raise ValueError(f"players with no games linking them to an anchor: {lost}")


def connected_to(pairings: Iterable[Pairing], root: str) -> list[Pairing]:
    """The pairings whose players are linked to ``root`` through games (the rest cannot
    be rated relative to it)."""
    pairings = [p for p in pairings if p.games > 0]
    reached, grew = {root}, True
    while grew:
        grew = False
        for p in pairings:
            if (p.a in reached) != (p.b in reached):
                reached |= {p.a, p.b}
                grew = True
    return [p for p in pairings if p.a in reached]


def player_name(generation: int) -> str:
    return f"gen_{generation:05d}"


def gating_pairings(metas: Mapping[int, Mapping[str, Any]]) -> list[Pairing]:
    """Every recorded gating match as a Pairing between ``gen_XXXXX`` players."""
    out = []
    for gen, meta in sorted(metas.items()):
        g = meta.get("gating") or {}
        if "w" in g and g.get("opponent") is not None:
            out.append(
                Pairing(player_name(gen), player_name(g["opponent"]), g["w"], g["d"], g["l"])
            )
    return out
