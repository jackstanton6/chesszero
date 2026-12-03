"""Metric logging behind a tiny interface (TensorBoard by default).

Everything in the training loop logs through :class:`MetricLogger`, so switching to
Trackio or Weights & Biases later means writing one new class, not touching the loop.

Metrics we log (docs/ARCHITECTURE.md, "Monitoring"): losses (policy, value, moves-left),
policy entropy, value accuracy, learning rate, game length, draw rate, decisive-game
rate, resign false-positive rate, samples/s, games/hour, GPU utilisation.

View with: ``tensorboard --logdir runs/<name>/tb``
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol


class MetricLogger(Protocol):
    def scalar(self, name: str, value: float, step: int) -> None: ...
    def text(self, name: str, value: str, step: int) -> None: ...
    def close(self) -> None: ...


class TensorBoardLogger:
    """Writes TensorBoard event files to ``log_dir``."""

    def __init__(self, log_dir: str | Path) -> None:
        from torch.utils.tensorboard import SummaryWriter  # lazy: torch import is slow

        # Flush every 15 s (default 120 s) so a long run shows up in TensorBoard promptly.
        self._writer = SummaryWriter(log_dir=str(log_dir), flush_secs=15)

    def scalar(self, name: str, value: float, step: int) -> None:
        self._writer.add_scalar(name, value, step)

    def text(self, name: str, value: str, step: int) -> None:
        self._writer.add_text(name, value, step)

    def close(self) -> None:
        self._writer.close()


class NullLogger:
    """Discards everything (tests, dry runs)."""

    def scalar(self, name: str, value: float, step: int) -> None:
        pass

    def text(self, name: str, value: str, step: int) -> None:
        pass

    def close(self) -> None:
        pass


def make_logger(kind: str, log_dir: str | Path) -> MetricLogger:
    if kind == "tensorboard":
        return TensorBoardLogger(log_dir)
    if kind == "none":
        return NullLogger()
    raise ValueError(f"unknown logger {kind!r} (expected 'tensorboard' or 'none')")
