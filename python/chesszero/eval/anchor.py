"""Anchor: rate a network on an external Elo scale by playing Stockfish at fixed levels.

Elo from self-play matches is a *private* scale: "gen 16 is +2700 over gen 0" says how
much better it is than a random net, not how it compares with anyone else, and it is
inflated because each net only meets its own family (a net learns to beat its parent's
particular habits). To say "about 1700" we need opponents whose rating is known.

Stockfish's ``UCI_LimitStrength`` / ``UCI_Elo`` plays at a requested strength. Since
Stockfish 16 its levels are fitted to the **CCRL Blitz** rating list (computer engines at
blitz) and cover 1320-3190. That is an engine rating list, not FIDE, Lichess or
Chess.com: no scale maps exactly onto human ratings, so the honest claim is
"≈ X on Stockfish's UCI_Elo scale at N nodes per move".

How a measurement works:

- Our side searches ``nodes`` simulations per move (no noise, best move), batched over all
  running games through ``_core.PositionSearch``; Stockfish gets ``movetime_ms`` per move
  and runs as several single-threaded processes in parallel.
- Games come in colour-swapped pairs from the same random opening (``opening_plies``
  random legal moves), like gating, so neither side gains from a lucky opening.
- The match is played in rounds at an **adaptive level**: each round is played at the
  Stockfish level nearest the current estimate, where a game says the most (a 50% score
  carries more information than a 95% one). All rounds are then fitted together by
  maximum likelihood (``eval.rating.fit_ratings``) with every Stockfish level as an
  anchor at its nominal Elo.

These games are measurement only and are never used for training (pure zero).
"""

from __future__ import annotations

import json
import os
import queue
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from chesszero import _core
from chesszero.eval.rating import Pairing, Rating, fit_ratings
from chesszero.eval.uci import UciEngine

STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
SF_MIN_ELO, SF_MAX_ELO = 1320, 3190
"""``UCI_Elo`` range of Stockfish 16+."""

Evaluate = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
"""(pieces, meta) compact batch -> (policy logits, wdl logits), e.g. InferenceNet.evaluate."""


@dataclass
class LevelResult:
    elo: int
    wins: int = 0
    draws: int = 0
    losses: int = 0

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses


@dataclass
class AnchorResult:
    """Our net's anchored rating plus the per-level results it was fitted from."""

    elo: float
    ci95: float
    games: int
    nodes: int
    movetime_ms: int
    levels: list[LevelResult] = field(default_factory=list)
    leaves_per_search: int = 1  # batching changes move choice slightly: keep it on record

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["elo"] = round(self.elo, 1)
        d["ci95"] = round(self.ci95, 1)
        return d


def level_name(elo: int) -> str:
    return f"sf_{elo}"


def fit_anchor(levels: Sequence[LevelResult]) -> Rating:
    """Maximum-likelihood rating of our net from its results against fixed levels."""
    pairings = [Pairing("net", level_name(lv.elo), lv.wins, lv.draws, lv.losses) for lv in levels]
    anchors = {level_name(lv.elo): float(lv.elo) for lv in levels}
    return fit_ratings(pairings, anchors)["net"]


def next_level(estimate: float, step: int = 50) -> int:
    """The Stockfish level to play next: the estimate rounded to ``step``, clamped."""
    return int(min(max(round(estimate / step) * step, SF_MIN_ELO), SF_MAX_ELO))


@dataclass
class _Game:
    index: int
    net_white: bool
    moves: list[str] = field(default_factory=list)
    fens: list[str] = field(default_factory=lambda: [STARTPOS])  # fens[i]: after i moves
    result: str | None = None  # "1-0" / "0-1" / "1/2-1/2"
    termination: str = ""

    @property
    def fen(self) -> str:
        return self.fens[-1]

    def history(self) -> tuple[str, list[str]]:
        """``(fen, moves)`` reaching the current position from the last capture or pawn
        move: all a repetition can look back to (the FEN's halfmove clock says how far),
        so Rust sees the real history at a bounded cost."""
        back = min(int(self.fen.split()[4]), len(self.moves))
        return self.fens[-1 - back], self.moves[len(self.moves) - back :]

    @property
    def white_to_move(self) -> bool:
        return self.fen.split()[1] == "w"

    @property
    def net_to_move(self) -> bool:
        return self.white_to_move == self.net_white

    def push(self, uci: str, max_plies: int) -> None:
        self.fens.append(_core.fen_after(self.fen, uci))
        self.moves.append(uci)
        outcome = _core.game_outcome(*self.history())  # Rust's rules, incl. threefold
        if outcome == "checkmate":
            self.result = "0-1" if self.white_to_move else "1-0"
        elif outcome is not None:
            self.result = "1/2-1/2"
        elif len(self.moves) >= max_plies:
            self.result, outcome = "1/2-1/2", "max_plies"
        self.termination = outcome or ""

    @property
    def net_points(self) -> float:
        if self.result == "1/2-1/2":
            return 0.5
        return 1.0 if (self.result == "1-0") == self.net_white else 0.0


def _random_opening(rng: np.random.Generator, plies: int, tries: int = 20) -> list[str]:
    """``plies`` random legal moves from the start that do not end the game."""
    for _ in range(tries):
        fen, moves = STARTPOS, []
        for _ in range(plies):
            legal = _core.legal_moves(fen)
            if not legal:
                break
            uci = legal[int(rng.integers(len(legal)))]
            fen = _core.fen_after(fen, uci)
            moves.append(uci)
        # With history, so an opening that already repeats a position is rejected too.
        if len(moves) == plies and _core.game_outcome(STARTPOS, moves) is None:
            return moves
    raise RuntimeError("could not find a random opening")


def _net_moves(
    games: list[_Game],
    evaluate: Evaluate,
    nodes: int,
    search: dict[str, Any],
    leaves_per_search: int = 1,
    max_batch: int | None = None,
) -> list[str]:
    """Best move of a fresh ``nodes``-simulation search in each game's position.

    Each network call is a GPU round trip, and a search needs ``nodes`` evaluations, so
    ``leaves_per_search`` > 1 (several leaves per search per call, kept apart by virtual
    loss) cuts the calls per move from ``nodes`` to about ``nodes / leaves_per_search``.
    """
    starts = [g.history() for g in games]
    ps = _core.PositionSearch(
        [fen for fen, _ in starts],
        nodes,
        leaves_per_search=leaves_per_search,
        moves=[moves for _, moves in starts],
        **search,
    )
    while True:
        pieces, meta = ps.prepare_batch()
        if len(pieces) == 0:
            break
        if max_batch is None or len(pieces) <= max_batch:
            ps.apply_batch(*evaluate(pieces, meta))
            continue
        # More leaves than the net's buffers hold: evaluate in slices, apply once.
        parts = [
            evaluate(pieces[i : i + max_batch], meta[i : i + max_batch])
            for i in range(0, len(pieces), max_batch)
        ]
        ps.apply_batch(np.concatenate([p for p, _ in parts]), np.concatenate([w for _, w in parts]))
    moves = [r["best_move"] for r in ps.results()]
    if any(m is None for m in moves):
        raise RuntimeError("search returned no move in a position that is not over")
    return moves


class EnginePool:
    """``size`` single-threaded UCI engines shared by a thread pool."""

    def __init__(self, path: str | Sequence[str], size: int, options: dict[str, str]) -> None:
        self.engines = [UciEngine(path, dict(options)) for _ in range(size)]
        for e in self.engines:
            e.start()
        self._free: queue.Queue[UciEngine] = queue.Queue()
        for e in self.engines:
            self._free.put(e)
        self._pool = ThreadPoolExecutor(max_workers=size)

    def set_option(self, name: str, value: str) -> None:
        for e in self.engines:
            e.set_option(name, value)

    def best_moves(self, games: list[_Game], movetime_ms: int) -> list[str]:
        def one(g: _Game) -> str:
            engine = self._free.get()
            try:
                return engine.best_move(g.moves, movetime_ms)
            finally:
                self._free.put(engine)

        return list(self._pool.map(one, games))

    def close(self) -> None:
        self._pool.shutdown()
        for e in self.engines:
            e.close()

    def __enter__(self) -> EnginePool:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def play_round(
    pool: EnginePool,
    evaluate: Evaluate,
    *,
    games: int,
    nodes: int,
    movetime_ms: int,
    search: dict[str, Any],
    rng: np.random.Generator,
    opening_plies: int = 8,
    max_plies: int = 450,
    index_offset: int = 0,
    leaves_per_search: int = 1,
    log: Callable[[str], None] | None = None,
    log_every_s: float = 30.0,
    max_batch: int | None = None,
) -> list[_Game]:
    """Play ``games`` (rounded up to even) games against ``pool``'s current level.

    ``log`` gets a progress line every ``log_every_s`` seconds (games finished, the longest
    running game), since a round only ends when its longest game does."""
    games += games % 2
    played: list[_Game] = []
    opening: list[str] = []
    for i in range(games):
        if i % 2 == 0:
            opening = _random_opening(rng, opening_plies)
        g = _Game(index_offset + i, net_white=i % 2 == 0)
        for uci in opening:
            if g.result is not None:
                break
            g.push(uci, max_plies)
        played.append(g)
    for e in pool.engines:
        e.new_game()
    started = last_log = time.perf_counter()
    while True:
        live = [g for g in played if g.result is None]
        if not live:
            return played
        now = time.perf_counter()
        if log is not None and now - last_log >= log_every_s:
            last_log = now
            log(
                f"[anchor]   {len(played) - len(live)}/{len(played)} games done, "
                f"longest running at ply {max(len(g.moves) for g in live)} "
                f"[{now - started:.0f}s]"
            )
        ours = [g for g in live if g.net_to_move]
        if ours:
            moves = _net_moves(ours, evaluate, nodes, search, leaves_per_search, max_batch)
            for g, uci in zip(ours, moves, strict=True):
                g.push(uci, max_plies)
        theirs = [g for g in played if g.result is None and not g.net_to_move]
        if theirs:
            for g, uci in zip(theirs, pool.best_moves(theirs, movetime_ms), strict=True):
                g.push(uci, max_plies)


def run_anchor(
    evaluate: Evaluate,
    *,
    engine_path: str | Sequence[str],
    games: int = 200,
    round_games: int = 50,
    nodes: int = 800,
    movetime_ms: int = 100,
    start_elo: float = 1600.0,
    search: dict[str, Any] | None = None,
    seed: int = 0,
    opening_plies: int = 8,
    max_plies: int = 450,
    engines: int | None = None,
    games_path: Path | None = None,
    log: Callable[[str], None] = print,
    leaves_per_search: int = 8,
    max_batch: int | None = None,
) -> AnchorResult:
    """Play ``games`` games against Stockfish at adaptive ``UCI_Elo`` levels; fit our Elo.

    ``search``: search settings for ``PositionSearch`` (noise keys are dropped).
    ``games_path``: append every game as one JSON line (moves in UCI, result, level).
    ``max_batch``: the most positions ``evaluate`` accepts at once (larger batches are
    split), e.g. ``InferenceNet.max_batch``.
    """
    search = {k: v for k, v in (search or {}).items() if not k.startswith("dirichlet")}
    rng = np.random.default_rng(seed)
    size = engines or max(1, min(16, (os.cpu_count() or 2) // 2))
    levels: dict[int, LevelResult] = {}
    estimate = start_elo
    played = 0
    options = {"UCI_LimitStrength": "true", "Threads": "1", "Hash": "16"}
    log(
        f"[anchor] {games} games at {nodes} nodes/move vs Stockfish ({size} engines, "
        f"{movetime_ms} ms/move), rounds of {min(round_games, games)}"
    )
    with EnginePool(engine_path, size, options) as pool:
        while played < games:
            level = next_level(estimate)
            pool.set_option("UCI_Elo", str(level))
            finished = play_round(
                pool,
                evaluate,
                games=min(round_games, games - played),
                nodes=nodes,
                movetime_ms=movetime_ms,
                search=search,
                rng=rng,
                opening_plies=opening_plies,
                max_plies=max_plies,
                index_offset=played,
                leaves_per_search=leaves_per_search,
                log=log,
                max_batch=max_batch,
            )
            played += len(finished)
            lv = levels.setdefault(level, LevelResult(level))
            for g in finished:
                pts = g.net_points
                lv.wins += pts == 1.0
                lv.draws += pts == 0.5
                lv.losses += pts == 0.0
            if games_path is not None:
                _append_games(games_path, level, finished)
            rating = fit_anchor(list(levels.values()))
            estimate = rating.elo
            s = sum(g.net_points for g in finished) / len(finished)
            log(
                f"[anchor] vs Stockfish UCI_Elo {level}: {100 * s:.0f}% over {len(finished)} "
                f"games -> estimate {rating.elo:.0f} +/- {rating.ci95:.0f}"
            )
    rating = fit_anchor(list(levels.values()))
    return AnchorResult(
        elo=rating.elo,
        ci95=rating.ci95,
        games=played,
        nodes=nodes,
        movetime_ms=movetime_ms,
        levels=sorted(levels.values(), key=lambda lv: lv.elo),
        leaves_per_search=leaves_per_search,
    )


def _append_games(path: Path, level: int, games: list[_Game]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for g in games:
            row = {
                "sf_elo": level,
                "net_white": g.net_white,
                "result": g.result,
                "termination": g.termination,
                "moves": g.moves,
            }
            f.write(json.dumps(row) + "\n")
