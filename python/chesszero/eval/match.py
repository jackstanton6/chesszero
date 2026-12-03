"""Play matches between two networks (used by gating and the ladder).

Each pairing plays openings in pairs with colours swapped, starting after a fixed number
of random plies (seeded), so neither side benefits from a lucky opening. No Dirichlet
noise, temperature 0 after the opening, a fixed simulation budget for both sides. Games
are written as PGN (we write PGN ourselves; python-chess is GPL and must not be a
dependency).

Implementation: ``SelfPlayManager``s in match mode (``paired_openings``, ``max_games``),
pipelined like self-play (``chesszero.inference.pipelined``). Model A plays white in
even-numbered games, black in odd ones. Each batch is split by ``batch_roots()``: the
player to move at a game's *root* owns that whole search, so its network evaluates every
leaf of it. Per-manager game indices are offset so they stay unique (and keep parity).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from chesszero import _core
from chesszero.constants import POLICY_SIZE
from chesszero.eval.elo import score
from chesszero.inference import PIPELINE_DEPTH, InferenceNet, Pending, pipelined
from chesszero.model.base import ChessNet
from chesszero.selfplay.driver import game_to_pgn


@dataclass
class MatchResult:
    """From model A's point of view."""

    wins: int
    draws: int
    losses: int
    pgn_path: Path | None = None
    white_wins: int = 0
    black_wins: int = 0
    rounds: int = 0
    # Set when a round-based match stopped early: the verdict decide() returned.
    decided_early: bool | None = None

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses

    @property
    def score(self) -> float:
        return score(self.wins, self.draws, self.losses)


class _SplitPending:
    """One manager's batch, evaluated half by model A and half by model B."""

    def __init__(self, n: int, a_owns: np.ndarray, pa: Pending | None, pb: Pending | None):
        self.n, self.a_owns, self.pa, self.pb = n, a_owns, pa, pb

    def wait(self) -> tuple[np.ndarray, np.ndarray]:
        policy = np.empty((self.n, POLICY_SIZE), dtype=np.float32)
        wdl = np.empty((self.n, 3), dtype=np.float32)
        for pending, mask in ((self.pa, self.a_owns), (self.pb, ~self.a_owns)):
            if pending is not None:
                policy[mask], wdl[mask] = pending.wait()
        return policy, wdl


def _play_round(
    net_a: InferenceNet,
    net_b: InferenceNet,
    games: int,
    sims: int,
    seed: int,
    index_offset: int,
    *,
    opening_plies: int,
    max_plies: int,
    in_flight: int,
    target_batch: int,
    search: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """``games`` (a multiple of 4) games on fresh managers; returns the finished games
    with ``game_index`` made unique (``index_offset`` + per-manager offset, parity kept:
    A is white in even games)."""
    per_manager = games // PIPELINE_DEPTH
    managers = [
        _core.SelfPlayManager(
            (seed + 7919 * j) % 2**63,
            concurrent_games=min(in_flight, per_manager),
            sims_full=sims,
            sims_fast=sims,
            p_full=1.0,
            temperature_plies=0,
            random_opening_plies=opening_plies,
            random_opening_min_plies=opening_plies,
            paired_openings=True,
            max_games=per_manager,
            target_batch=target_batch,
            max_plies=max_plies,
            resign_enabled=False,
            tree_reuse=False,  # the subtree after a move was built by the other net
            **{**(search or {}), "dirichlet_epsilon": 0.0},
        )
        for j in range(PIPELINE_DEPTH)
    ]
    index_of = {id(m): j for j, m in enumerate(managers)}

    def submit(slot: int, mgr: Any, pieces: np.ndarray, meta: np.ndarray) -> _SplitPending:
        # Model A plays white in each manager's even games.
        a_owns = np.array([white == (g % 2 == 0) for g, white in mgr.batch_roots()])
        pa = net_a.submit(pieces[a_owns], meta[a_owns], slot) if a_owns.any() else None
        pb = net_b.submit(pieces[~a_owns], meta[~a_owns], slot) if (~a_owns).any() else None
        return _SplitPending(len(pieces), a_owns, pa, pb)

    finished: list[dict[str, Any]] = []

    def collect(mgr: Any) -> bool:
        for g in mgr.drain_finished():
            g["game_index"] += index_offset + index_of[id(mgr)] * per_manager
            finished.append(g)
        return True

    pipelined(managers, submit, collect)
    for mgr in managers:  # the last games end inside the final prepare_batch
        collect(mgr)
    if len(finished) != games:
        raise RuntimeError(f"match round finished {len(finished)} of {games} games")
    return finished


def play_match(
    model_a: ChessNet,
    model_b: ChessNet,
    games: int,
    sims: int,
    seed: int,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = torch.bfloat16,
    compile: bool = False,
    opening_plies: int = 8,
    max_plies: int = 450,
    concurrency: int = 2048,
    search: dict[str, Any] | None = None,
    pgn_path: Path | None = None,
    name_a: str = "A",
    name_b: str = "B",
    round_games: int = 0,
    decide: Callable[[int, int, int], bool | None] | None = None,
) -> MatchResult:
    """Play up to ``games`` games between two models (rounded up to a multiple of 4:
    pairs of colour-swapped games, split over the pipelined managers). Result is A's view.

    With ``round_games`` > 0 the match is played in rounds of that many games, and after
    each complete round ``decide(wins, draws, losses)`` may end it early by returning
    True/False (see ``eval.gating.decide_early``). The compiled inference copies are
    built once and reused by every round.

    ``search`` holds extra ``SearchConfig`` settings (e.g. ``cpuct_init``); Dirichlet
    noise is always off. ``dtype``/``compile`` configure the inference copies (see
    ``chesszero.inference``).
    """
    step = 2 * PIPELINE_DEPTH
    games = -(-games // step) * step
    round_size = games if round_games <= 0 else -(-min(round_games, games) // step) * step
    in_flight = -(-concurrency // PIPELINE_DEPTH)
    # No new games start in a match, so as games finish the batches would shrink and the
    # last long games would crawl along in lock-step. target_batch makes each search
    # contribute several leaves instead (up to max_leaves_per_tree).
    target_batch = in_flight
    max_batch = target_batch + min(in_flight, round_size // PIPELINE_DEPTH)
    net_a = InferenceNet(model_a, device, dtype, max_batch=max_batch, compile=compile)
    net_b = InferenceNet(model_b, device, dtype, max_batch=max_batch, compile=compile)

    result = MatchResult(0, 0, 0, pgn_path)
    finished: list[dict[str, Any]] = []
    played = 0
    while played < games:
        size = min(round_size, games - played)
        round_games_list = _play_round(
            net_a,
            net_b,
            size,
            sims,
            (seed + 104_729 * result.rounds) % 2**63,
            played,
            opening_plies=opening_plies,
            max_plies=max_plies,
            in_flight=in_flight,
            target_batch=target_batch,
            search=search,
        )
        played += size
        result.rounds += 1
        for g in round_games_list:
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
        finished.extend(round_games_list)
        if decide is not None and played < games:
            verdict = decide(result.wins, result.draws, result.losses)
            if verdict is not None:
                result.decided_early = verdict
                break

    finished.sort(key=lambda g: g["game_index"])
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
