"""Minimal UCI client for talking to a reference engine (ladder anchoring only).

We write our own ~100-line client instead of using python-chess because python-chess
is GPL-3.0, which would force GPL on ChessZero (docs/ARCHITECTURE.md, "Licences").
Running a GPL engine such as Stockfish as a *separate process* over UCI is fine.

Protocol subset needed: ``uci``/``uciok``, ``setoption name X value Y``,
``isready``/``readyok``, ``ucinewgame``, ``position startpos moves ...``,
``go movetime N`` / ``go nodes N``, read until ``bestmove``.
"""

from __future__ import annotations

from pathlib import Path


class UciEngine:
    def __init__(self, path: str | Path, options: dict[str, str] | None = None) -> None:
        self.path = Path(path)
        self.options = options or {}

    def start(self) -> None:
        """TODO(phase4): subprocess.Popen with pipes; send uci, options, isready."""
        raise NotImplementedError("phase 4: UCI client")

    def best_move(self, moves: list[str], movetime_ms: int) -> str:
        """TODO(phase4)"""
        raise NotImplementedError("phase 4: UCI client")

    def close(self) -> None:
        """TODO(phase4): send quit, wait, kill on timeout."""
        raise NotImplementedError("phase 4: UCI client")
