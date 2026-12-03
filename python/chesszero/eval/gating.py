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
from chesszero.eval.elo import score


def should_promote(cfg: GatingCfg, wins: int, draws: int, losses: int) -> bool:
    """Decision rule for a finished gating match (result from the candidate's view)."""
    s = score(wins, draws, losses)
    if cfg.mode == "gate":
        return s >= cfg.threshold
    if cfg.mode == "latest":
        return s >= cfg.regression_floor
    raise ValueError(f"unknown gating mode {cfg.mode!r}")
