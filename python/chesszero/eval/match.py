"""Play matches between two networks (used by gating and the ladder).

Each pairing plays openings in pairs with colours swapped, starting after a fixed number
of random plies (seeded), so neither side benefits from a lucky opening. No Dirichlet
noise, temperature 0 after the opening, a fixed simulation budget for both sides. Games
are written as PGN (we write PGN ourselves; python-chess is GPL and must not be a
dependency).

Implementation: the ``SelfPlayManager`` in match mode (``paired_openings``,
``max_games``). Model A plays white in even-numbered games, black in odd ones. Each
batch is split by ``batch_roots()``: the player to move at a game's *root* owns that
whole search, so its network evaluates every leaf of it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from chesszero import _core
from chesszero.constants import POLICY_SIZE
from chesszero.eval.elo import score
from chesszero.model.base import ChessNet
from chesszero.selfplay.driver import evaluate_batch, game_to_pgn


@dataclass
class MatchResult:
    """From model A's point of view."""

    wins: int
    draws: int
    losses: int
    pgn_path: Path | None = None
    white_wins: int = 0
    black_wins: int = 0

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def score(self) -> float:
        return score(self.wins, self.draws, self.losses)


def play_match(
    model_a: ChessNet,
    model_b: ChessNet,
    games: int,
    sims: int,
    seed: int,
    *,
    device: torch.device | str = "cpu",
    amp_dtype: torch.dtype | None = None,
    opening_plies: int = 8,
    max_plies: int = 450,
    concurrency: int = 256,
    search: dict[str, Any] | None = None,
    pgn_path: Path | None = None,
    name_a: str = "A",
    name_b: str = "B",
) -> MatchResult:
    """Play ``games`` games (rounded up to even) between two models. Result is A's view.

    ``search`` holds extra ``SearchConfig`` settings (e.g. ``cpuct_init``); Dirichlet
    noise is always off.
    """
    games += games % 2
    device = torch.device(device)
    mgr = _core.SelfPlayManager(
        seed,
        concurrent_games=min(concurrency, games),
        sims_full=sims,
        sims_fast=sims,
        p_full=1.0,
        temperature_plies=0,
        random_opening_plies=opening_plies,
        random_opening_min_plies=opening_plies,
        paired_openings=True,
        max_games=games,
        max_plies=max_plies,
        resign_enabled=False,
        **{**(search or {}), "dirichlet_epsilon": 0.0},
    )
    model_a.eval()
    model_b.eval()
    result = MatchResult(0, 0, 0, pgn_path)
    finished: list[dict[str, Any]] = []
    while True:
        planes = mgr.prepare_batch()
        n = len(planes)
        if n == 0:
            break
        roots = mgr.batch_roots()
        a_owns = np.array([white == (g % 2 == 0) for g, white in roots])
        policy = np.empty((n, POLICY_SIZE), dtype=np.float32)
        wdl = np.empty((n, 3), dtype=np.float32)
        for model, mask in ((model_a, a_owns), (model_b, ~a_owns)):
            if mask.any():
                policy[mask], wdl[mask] = evaluate_batch(model, planes[mask], device, amp_dtype)
        mgr.apply_batch(policy, wdl)
        finished.extend(mgr.drain_finished())
    # The last games end inside the final prepare_batch, which then returns n == 0.
    finished.extend(mgr.drain_finished())
    if len(finished) != games:
        raise RuntimeError(f"match finished {len(finished)} of {games} games")

    finished.sort(key=lambda g: g["game_index"])
    for g in finished:
        a_white = g["game_index"] % 2 == 0
        r = g["result_str"]
        if r == "1/2-1/2":
            result.draws += 1
        elif (r == "1-0") == a_white:
            result.wins += 1
        else:
            result.losses += 1
        result.white_wins += r == "1-0"
        result.black_wins += r == "0-1"

    if pgn_path is not None:
        pgn_path = Path(pgn_path)
        pgn_path.parent.mkdir(parents=True, exist_ok=True)
        text = "".join(
            game_to_pgn(
                g,
                generation=-1,
                round_no=g["game_index"] + 1,
                sims=str(sims),
                white=name_a if g["game_index"] % 2 == 0 else name_b,
                black=name_b if g["game_index"] % 2 == 0 else name_a,
                event="chesszero match",
            )
            for g in finished
        )
        tmp = pgn_path.with_name(pgn_path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, pgn_path)
    return result
