"""Minimal UCI client for talking to a reference engine (ladder anchoring only).

We write our own ~100-line client instead of using python-chess because python-chess
is GPL-3.0, which would force GPL on ChessZero (docs/ARCHITECTURE.md, "Licences").
Running a GPL engine such as Stockfish as a *separate process* over UCI is fine.

Protocol subset: ``uci``/``uciok``, ``setoption name X value Y``, ``isready``/``readyok``,
``ucinewgame``, ``position startpos moves ...``, ``go movetime N`` / ``go nodes N``,
read until ``bestmove``.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Self


class UciError(RuntimeError):
    """Raised when the external UCI engine exits unexpectedly or sends malformed output."""


class UciEngine:
    def __init__(self, path: str | Path, options: dict[str, str] | None = None) -> None:
        self.path = str(path)
        self.options = options or {}
        self._proc: subprocess.Popen[str] | None = None

    def _send(self, line: str) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise UciError("UCI engine is not started")
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()

    def _read_until(self, prefix: str) -> str:
        if self._proc is None or self._proc.stdout is None:
            raise UciError("UCI engine is not started")
        for raw in self._proc.stdout:
            line = raw.strip()
            if line == prefix or line.startswith(prefix + " "):
                return line
        raise UciError(f"UCI engine closed stdout before sending {prefix!r}")

    def start(self) -> None:
        """Spawn the UCI process, apply configured options, and wait for ``readyok``."""
        self._proc = subprocess.Popen(
            [self.path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._send("uci")
        self._read_until("uciok")
        for name, value in self.options.items():
            self._send(f"setoption name {name} value {value}")
        self._send("isready")
        self._read_until("readyok")

    def new_game(self) -> None:
        self._send("ucinewgame")
        self._send("isready")
        self._read_until("readyok")

    def best_move(
        self,
        moves: list[str],
        movetime_ms: int | None = None,
        *,
        nodes: int | None = None,
        fen: str | None = None,
    ) -> str:
        """Ask the engine for its best move (standard UCI) from ``startpos`` or ``fen``."""
        pos = f"position fen {fen}" if fen else "position startpos"
        if moves:
            pos += " moves " + " ".join(moves)
        self._send(pos)
        if nodes is not None:
            self._send(f"go nodes {nodes}")
        else:
            ms = 100 if movetime_ms is None else movetime_ms
            self._send(f"go movetime {ms}")
        line = self._read_until("bestmove")
        parts = line.split()
        if len(parts) < 2:
            raise UciError(f"malformed bestmove line: {line!r}")
        return parts[1]

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                self._send("quit")
                self._proc.wait(timeout=3)
        except (OSError, subprocess.TimeoutExpired, UciError):
            self._proc.kill()
            self._proc.wait(timeout=3)
        finally:
            self._proc = None

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
