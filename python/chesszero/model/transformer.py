"""Leela "BT"-style transformer: one token per square.

Why a transformer for chess? Attention lets every square look at every other square in
one layer (a rook on a1 "sees" a8 immediately), while a convolution needs many layers to
spread information across the board. Leela's transformer nets (BT1-BT4) overtook its
best ResNets with fewer parameters (lczero.org blog, "Transformer Progress", 2024).

Architecture (docs/ARCHITECTURE.md, "Network"):

1. **Embedding**: (B, 22, 8, 8) -> (B, 64, 22) tokens -> Linear(22, d) + learned
   position embedding (64, d).
2. **Encoder**: ``n_layers`` x [pre-LayerNorm, multi-head self-attention, residual,
   pre-LayerNorm, FFN (d -> ffn_dim -> d, GELU), residual].
3. **Policy head** (attention policy): project tokens to queries Q and keys K
   (B, 64, d_k); logits[from, to] = Q_from . K_to / sqrt(d_k) gives a (B, 64, 64) map;
   gather the 1792 from->to entries of the move list, plus 66 under-promotion logits
   from a small linear layer on the rank-7 "from" tokens -> (B, 1858).
4. **Value head**: Linear(d, 32) per token -> flatten (B, 2048) -> Linear(2048, 128)
   -> ReLU -> Linear(128, 3) WDL logits.
5. **Moves-left head** (optional): like the value head with one output.

Sizes (approximate parameter counts; see FEASIBILITY.md):

========  =======  ========  =======  ========  ===========
name      d_model  n_layers  n_heads  ffn_dim   params
========  =======  ========  =======  ========  ===========
tiny      128      6         4        256       ~1.1 M
small     256      10        8        512       ~5.7 M
medium    384      12        12       768       ~15 M
========  =======  ========  =======  ========  ===========

Optional later (Phase 4 experiments): Leela's "smolgen" dynamic attention bias, which
adds position-dependent attention biases cheaply and was one of BT2's main gains.
"""

from __future__ import annotations

import torch

from chesszero.config import ModelCfg
from chesszero.model.base import ChessNet, NetOutput


class ChessTransformer(ChessNet):
    arch_name = "transformer"

    def __init__(self, cfg: ModelCfg) -> None:
        super().__init__()
        self.cfg = cfg
        # TODO(phase2): build embedding, encoder layers (torch.nn.TransformerEncoderLayer
        # with norm_first=True and batch_first=True is fine to start), and the heads.

    def forward(self, planes: torch.Tensor) -> NetOutput:
        # TODO(phase2): planes (B, 22, 8, 8) -> tokens (B, 64, 22) via
        # planes.flatten(2).transpose(1, 2); then embed, encode, heads.
        raise NotImplementedError("phase 2: transformer forward pass")
