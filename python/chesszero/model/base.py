"""The interface every ChessZero network implements.

Input:  ``planes``  float tensor (B, 22, 8, 8)  (docs/ARCHITECTURE.md, "Board encoding")
Output: :class:`NetOutput` with

- ``policy``      (B, 1858) logits over the move list (illegal moves are masked later)
- ``wdl``         (B, 3)    logits for win / draw / loss, side-to-move view
- ``moves_left``  (B,)      predicted plies until game end, or ``None`` (optional head)

The ONNX export uses the same names for its outputs (``policy``, ``wdl``, ``moves_left``),
which is what the Rust ``OrtBackend`` looks up.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class NetOutput:
    policy: torch.Tensor
    wdl: torch.Tensor
    moves_left: torch.Tensor | None = None
    aux_root_wdl: torch.Tensor | None = None


class ChessNet(nn.Module):
    """Base class: subclasses implement :meth:`forward`."""

    arch_name: str = "base"

    def forward(self, planes: torch.Tensor) -> NetOutput:  # pragma: no cover - abstract
        raise NotImplementedError

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
