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

import math

import torch
import torch.nn.functional as F
from torch import nn

from chesszero import _core
from chesszero.config import ModelCfg
from chesszero.constants import NUM_PLANES, POLICY_SIZE
from chesszero.model.base import ChessNet, NetOutput

VALUE_CHANNELS = 32
"""Per-square width of the value head before flattening (64 x 32 = 2048)."""


def _policy_gather_index() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Index tensors that turn the (64 x 64) attention map into the 1858-entry policy.

    Returns ``(gather, promo_flat, promo_piece)``:

    - ``gather`` (1858,): position of each policy entry in ``cat([qk.flatten(), promo])``,
      i.e. ``from * 64 + to`` for plain moves and ``4096 + j`` for the j-th under-promotion.
    - ``promo_flat`` (66,): ``from * 64 + to`` of each under-promotion.
    - ``promo_piece`` (66,): 0 = knight, 1 = bishop, 2 = rook.
    """
    table = torch.from_numpy(_core.policy_table())  # (1858, 3): from, to, promo
    flat = table[:, 0] * 64 + table[:, 1]
    is_promo = table[:, 2] >= 0
    gather = flat.clone()
    gather[is_promo] = 64 * 64 + torch.arange(int(is_promo.sum()))
    return gather, flat[is_promo], table[is_promo, 2]


class SelfAttention(nn.Module):
    """Multi-head self-attention with a fused QKV projection and
    ``F.scaled_dot_product_attention`` (flash / memory-efficient kernels).

    Parameter names match ``nn.MultiheadAttention`` (``in_proj_weight``,
    ``in_proj_bias``, ``out_proj``) so checkpoints of the earlier
    ``nn.TransformerEncoderLayer`` version load unchanged.
    """

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model {d_model} is not divisible by n_heads {n_heads}")
        self.n_heads = n_heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d_model, d_model))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * d_model))
        self.out_proj = nn.Linear(d_model, d_model)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias)
        q, k, v = qkv.view(b, t, 3, self.n_heads, d // self.n_heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)  # (b, heads, t, d_head)
        return self.out_proj(y.transpose(1, 2).reshape(b, t, d))


class EncoderLayer(nn.Module):
    """Pre-LayerNorm transformer block: x + Attn(LN(x)), then x + FFN(LN(x)).

    Written out instead of using ``nn.TransformerEncoderLayer`` because the built-in
    layer's inference fast path is one opaque fused op that ``torch.compile`` cannot see
    into: with this plain version, compile fuses the LayerNorms with the surrounding
    adds and casts (~25% faster inference for the tiny net). Pre-LN keeps gradients
    well-behaved without a long warm-up; that is why nearly every modern transformer
    uses it. Same parameter names as the built-in layer.
    """

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.self_attn = SelfAttention(d_model, n_heads)
        self.linear1 = nn.Linear(d_model, ffn_dim)
        self.linear2 = nn.Linear(ffn_dim, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x))
        return x + self.linear2(F.gelu(self.linear1(self.norm2(x))))


class Encoder(nn.Module):
    def __init__(self, cfg: ModelCfg) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            EncoderLayer(cfg.d_model, cfg.n_heads, cfg.ffn_dim) for _ in range(cfg.n_layers)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class ChessTransformer(ChessNet):
    arch_name = "transformer"

    def __init__(self, cfg: ModelCfg) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # 1. Embedding: each square's 22 plane bits -> a d-dim token, plus a learned
        #    "which square am I" vector. Without the position embedding, attention is
        #    permutation-invariant and could not tell a1 from h8.
        self.embed = nn.Linear(NUM_PLANES, d)
        self.pos = nn.Parameter(torch.randn(64, d) * 0.02)

        # 2. Encoder: n_layers pre-LayerNorm blocks (no dropout: self-play data is
        #    plentiful and never repeats exactly).
        self.encoder = Encoder(cfg)
        self.final_norm = nn.LayerNorm(d)  # pre-norm stacks need one at the end

        # 3. Attention policy head: logit(from -> to) = q_from . k_to / sqrt(d).
        self.policy_q = nn.Linear(d, d)
        self.policy_k = nn.Linear(d, d)
        # Under-promotions reuse the from->to logit plus a per-piece offset read off the
        # destination square ("promoting to a knight here is unusually good").
        self.promo_offset = nn.Linear(d, 3)
        gather, promo_flat, promo_piece = _policy_gather_index()
        self.register_buffer("policy_gather", gather, persistent=False)
        self.register_buffer("promo_flat", promo_flat, persistent=False)
        self.register_buffer("promo_to", promo_flat % 64, persistent=False)
        self.register_buffer("promo_piece", promo_piece, persistent=False)

        # 4. Value head: WDL logits. Flattening keeps *where* things are, which a mean-pool
        #    would throw away.
        self.value = nn.Sequential(
            nn.Linear(d, VALUE_CHANNELS),
            nn.Flatten(1),
            nn.Linear(64 * VALUE_CHANNELS, cfg.value_hidden),
            nn.ReLU(),
            nn.Linear(cfg.value_hidden, 3),
        )

        # 5. Optional moves-left head (predicted plies to game end, >= 0).
        self.moves_left = (
            nn.Sequential(
                nn.Linear(d, 8),
                nn.Flatten(1),
                nn.Linear(64 * 8, cfg.value_hidden),
                nn.ReLU(),
                nn.Linear(cfg.value_hidden, 1),
                nn.Softplus(),
            )
            if cfg.moves_left_head
            else None
        )

        # 6. Start neutral: zero the last layer of the policy and value heads, so an
        #    untrained net gives exactly uniform priors and W = D = L. A random init
        #    instead gives every position a small arbitrary value (about -0.05 here),
        #    which makes an exact repetition draw (0) look attractive to both sides and
        #    fills generation 0 with shuffling draws. Gradients still flow: the query
        #    weights get gradient through the (non-zero) keys, then the keys through q.
        for layer in (self.policy_q, self.promo_offset, self.value[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, planes: torch.Tensor) -> NetOutput:
        b = planes.shape[0]
        # (B, 22, 8, 8) -> (B, 64, 22): token i is square i (a1 = 0), matching the
        # policy table's square numbering.
        tokens = planes.flatten(2).transpose(1, 2)
        x = self.embed(tokens) + self.pos
        x = self.final_norm(self.encoder(x))  # (B, 64, d)

        q, k = self.policy_q(x), self.policy_k(x)
        qk = (q @ k.transpose(1, 2)) / math.sqrt(q.shape[-1])  # (B, from 64, to 64)
        qk = qk.flatten(1)  # (B, 4096)
        offsets = self.promo_offset(x)  # (B, 64, 3)
        promo = qk[:, self.promo_flat] + offsets[:, self.promo_to, self.promo_piece]
        policy = torch.cat([qk, promo], dim=1)[:, self.policy_gather]
        assert policy.shape == (b, POLICY_SIZE)

        wdl = self.value(x)
        ml = self.moves_left(x).squeeze(1) if self.moves_left is not None else None
        return NetOutput(policy=policy, wdl=wdl, moves_left=ml)
