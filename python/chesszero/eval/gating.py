"""Gating: should the candidate replace the current best network?

Two modes (``gating.mode`` in the config; discussion in docs/ARCHITECTURE.md, "Gating"):

- ``"gate"`` (AlphaGo Zero): the candidate plays ``games`` games against the best net
  and is promoted only if it scores at least ``threshold`` (55%). Safe, but can slow
  progress when improvements are small.
- ``"latest"`` (AlphaZero, Leela): always promote, but reject an obvious regression
  (score below ``regression_floor``, e.g. 45%), which catches bugs and bad LR spikes.

With ``gating.latest_from_generation`` set, a run can use ``"gate"`` for early
sanity-check generations and automatically switch to ``"latest"`` afterward.
"""

from __future__ import annotations

from dataclasses import replace

from chesszero.config import GatingCfg
from chesszero.eval.elo import score, score_stderr

EARLY_STOP_Z = 2.576
"""Two-sided 99% normal quantile used by :func:`decide_early`."""


def effective_gating_cfg(cfg: GatingCfg, candidate_generation: int) -> GatingCfg:
    """Apply ``latest_from_generation`` override when configured."""
    if (
        cfg.latest_from_generation is not None
        and candidate_generation >= cfg.latest_from_generation
    ):
        return replace(cfg, mode="latest")
    return cfg


def should_promote(cfg: GatingCfg, wins: int, draws: int, losses: int) -> bool:
    """Decision rule for a finished gating match (result from the candidate's view)."""
    s = score(wins, draws, losses)
    if cfg.mode == "gate":
        return s >= cfg.threshold
    if cfg.mode == "latest":
        return s >= cfg.regression_floor
    raise ValueError(f"unknown gating mode {cfg.mode!r}")


def decide_early(
    cfg: GatingCfg,
    wins: int,
    draws: int,
    losses: int,
    stderr: float | None = None,
) -> bool | None:
    """Sequential gating: after a complete round, is the outcome already clear?

    Returns True (promote) if even the 99% lower bound of the score clears the bar,
    False (reject) if even the 99% upper bound misses it, else None (play another
    round). Pass ``stderr`` from :func:`chesszero.eval.elo.pentanomial_stderr` for
    paired-opening matches; defaults to per-game :func:`score_stderr`.
    """
    if wins + draws + losses == 0:
        return None
    s = score(wins, draws, losses)
    se = score_stderr(wins, draws, losses) if stderr is None else stderr
    if se <= 0.0:
        # Every pair scored the same (e.g. all drawn): the estimate says "no variance",
        # which would stop the match on the spot. Never stop early on that.
        return None
    margin = EARLY_STOP_Z * se
    bar = cfg.threshold if cfg.mode == "gate" else cfg.regression_floor
    if s - margin >= bar:
        return True
    if s + margin < bar:
        return False
    return None
