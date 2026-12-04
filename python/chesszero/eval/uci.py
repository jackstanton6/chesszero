"""Minimal UCI client for talking to a reference engine (ladder anchoring only).

We write our own ~100-line client instead of using python-chess because python-chess
is GPL-3.0, which would force GPL on ChessZero (docs/ARCHITECTURE.md, "Licences").
Running a GPL engine such as Stockfish as a *separate process* over UCI is fine.

Protocol subset: ``uci``/``uciok``, ``setoption name X value Y``, ``isready``/``readyok``,
``ucinewgame``, ``position startpos moves ...``, ``go movetime N`` / ``go nodes N``,
read until ``bestmove``.
"""

from __future__ import annotations

import queue
import subprocess
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Self

READ_TIMEOUT_S = 60.0
"""Longest wait for any expected reply (``uciok``, ``readyok``, ``bestmove``): an engine
that goes quiet must not block a training run forever."""


class UciError(RuntimeError):
    """Raised when the external UCI engine exits unexpectedly or sends malformed output."""


class UciEngine:
    def __init__(
        self, path: str | Path | Sequence[str], options: dict[str, str] | None = None
    ) -> None:
        """``path``: the engine binary, or a whole command line as a list."""
        self.command = [str(path)] if isinstance(path, (str, Path)) else [str(p) for p in path]
        self.options = options or {}
        self.timeout = READ_TIMEOUT_S
        self._proc: subprocess.Popen[str] | None = None
        self._lines: queue.Queue[str | None] = queue.Queue()

    def _send(self, line: str) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise UciError("UCI engine is not started")
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()

    def _pump(self, stdout: object) -> None:
        """Reader thread: forward every output line to the queue; None marks EOF."""
        try:
            for raw in stdout:  # type: ignore[attr-defined]
                self._lines.put(raw.strip())
        finally:
            self._lines.put(None)

    def _read_until(self, prefix: str) -> str:
        """The next line that starts with ``prefix``; kills the engine and raises UciError
        if none arrives within ``self.timeout`` seconds or the engine exits."""
        if self._proc is None:
            raise UciError("UCI engine is not started")
        while True:
            try:
                line = self._lines.get(timeout=self.timeout)
            except queue.Empty:
                self._proc.kill()
                msg = f"no {prefix!r} from the UCI engine within {self.timeout:.0f}s"
                raise UciError(msg) from None
            if line is None:
                raise UciError(f"UCI engine closed stdout before sending {prefix!r}")
            if line == prefix or line.startswith(prefix + " "):
                return line

    def start(self) -> None:
        """Spawn the UCI process, apply configured options, and wait for ``readyok``."""
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._lines = queue.Queue()
        threading.Thread(target=self._pump, args=(self._proc.stdout,), daemon=True).start()
        self._send("uci")
        self._read_until("uciok")
        for name, value in self.options.items():
            self._send(f"setoption name {name} value {value}")
        self._send("isready")
        self._read_until("readyok")

    def set_option(self, name: str, value: str) -> None:
        """Change an option between games (e.g. ``UCI_Elo``) and wait for ``readyok``."""
        self.options[name] = value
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
        if len(parts) < 2 or parts[1] in ("(none)", "0000"):
            raise UciError(f"no move in bestmove line: {line!r}")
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
