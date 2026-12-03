"""ResNet fallback (AlphaZero / early Leela style), behind the same interface.

Why keep it? Transformers trained from scratch can be data-hungry, and per evaluation a
small ResNet is cheap and very well understood. If the transformer stalls, we switch
(decision criteria: docs/PLAN.md, Phase 4, "Transformer vs ResNet decision point").

Architecture (default 10 blocks x 128 filters, ~3 M trunk + ~3.8 M policy-head params):

1. Input conv 3x3, 22 -> F channels, BatchNorm, ReLU.
2. ``blocks`` x residual block: [conv3x3, BN, ReLU, conv3x3, BN, (optional
   squeeze-excitation), + skip, ReLU].
3. Policy head: conv1x1 F -> 32, BN, ReLU, flatten (B, 2048), Linear(2048, 1858).
4. Value head: conv1x1 F -> 32, BN, ReLU, flatten, Linear(2048, 128), ReLU, Linear(128, 3).
5. Moves-left head (optional): same shape as the value head with one output.
"""

from __future__ import annotations

import torch

from chesszero.config import ModelCfg
from chesszero.model.base import ChessNet, NetOutput


class ChessResNet(ChessNet):
    arch_name = "resnet"

    def __init__(self, cfg: ModelCfg) -> None:
        super().__init__()
        self.cfg = cfg
        # TODO(phase4): build the layers described in the module docstring.

    def forward(self, planes: torch.Tensor) -> NetOutput:
        raise NotImplementedError("phase 4: ResNet forward pass")
