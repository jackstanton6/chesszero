"""Gating: should the candidate replace the current best network?

Two modes (``gating.mode`` in the config; discussion in docs/ARCHITECTURE.md, "Gating"):

- ``"gate"`` (AlphaGo Zero): the candidate plays ``games`` games against the best net
  and is promoted only if it scores at least ``threshold`` (55%). Safe, but can slow
  progress when improvements are small.
- ``"latest"`` (AlphaZero, Leela): always promote, but reject an obvious regression
  (score below ``regression_floor``, e.g. 45%), which catches bugs and bad LR spikes.
"""

from __future__ import annotations

from chesszero.config import GatingCfg
from chesszero.eval.elo import score, score_stderr

EARLY_STOP_Z = 2.576
"""Two-sided 99% normal quantile used by :func:`decide_early`."""


def should_promote(cfg: GatingCfg, wins: int, draws: int, losses: int) -> bool:
    """Decision rule for a finished gating match (result from the candidate's view)."""
    s = score(wins, draws, losses)
    if cfg.mode == "gate":
        return s >= cfg.threshold
    if cfg.mode == "latest":
        return s >= cfg.regression_floor
    raise ValueError(f"unknown gating mode {cfg.mode!r}")


def decide_early(cfg: GatingCfg, wins: int, draws: int, losses: int) -> bool | None:
    """Sequential gating: after a complete round, is the outcome already clear?

    Returns True (promote) if even the 99% lower bound of the score clears the bar,
    False (reject) if even the 99% upper bound misses it, else None (play another
    round). The bar is ``threshold`` in "gate" mode and ``regression_floor`` in
    "latest" mode. When the rounds run out, :func:`should_promote` decides as before,
    so close calls are judged exactly as without early stopping; only lopsided
    matches get shorter (the common case early in a run: e.g. 80% after 100 games).

    Checking after *complete* rounds matters: inside a round the short (usually
    decisive) games finish first, so a running score would be biased.
    """
    if wins + draws + losses == 0:
        return None
    s = score(wins, draws, losses)
    margin = EARLY_STOP_Z * score_stderr(wins, draws, losses)
    bar = cfg.threshold if cfg.mode == "gate" else cfg.regression_floor
    if s - margin >= bar:
        return True
    if s + margin < bar:
        return False
    return None
