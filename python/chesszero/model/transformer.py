"""Leela "BT"-style chess transformer: one token per square.

Upgraded for Phase 4 with modern chess-transformer inductive biases:

1. **Embedding + nonlinear piece-square block**: ``(B, 22, 8, 8) -> (B, 64, 22)`` ->
   ``Linear(22, d) + pos(64, d)``, followed by an optional residual per-square MLP so
   piece-type and square coordinates interact nonlinearly before Layer 1 attention.
2. **Encoder**: ``n_layers`` pre-norm blocks with:
   - ``RMSNorm`` (faster and cleaner under ``torch.compile`` than LayerNorm)
   - Multi-head self-attention with optional **QK-Norm** (prevents logit spikes in long
     non-stationary RL runs), **learned 2D relative position bias** ``(Δrank, Δfile)``,
     and optional Leela-style **smolgen** (dynamic position-dependent attention bias).
   - **SwiGLU** FFN (or GELU FFN when ``swiglu=False``).
3. **Policy head** (attention policy): nonlinear token projection -> ``Q, K`` of width
   ``min(d, policy_head_dim)`` -> ``(B, 64, 64)`` -> direct slice of the 1792 plain moves
   concatenated with the 66 under-promotion logits (from-to logit + rank-8 piece offset).
4. **Value head**: ``Linear(d, 32) -> SiLU -> Flatten(2048) -> Linear(2048, vh) -> SiLU
   -> Linear(vh, 3)`` WDL logits.
5. **Optional heads**: ``moves_left`` (predicted plies / 100) and training-only
   ``aux_root_wdl`` (predicts search ``root_wdl`` for cleaner trunk gradients at zero
   inference cost).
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

NUM_PLAIN_MOVES = 1792
"""First 1792 entries of the 1858 policy table are plain from->to moves; last 66 are promos."""


def _make_norm(dim: int, rms: bool) -> nn.Module:
    return nn.RMSNorm(dim) if rms else nn.LayerNorm(dim)


def smolgen_gen_size(cfg: ModelCfg) -> int:
    """Per-head smolgen width (``smolgen_gen_size``, defaulting to ``smolgen_hidden``)."""
    return cfg.smolgen_hidden if cfg.smolgen_gen_size is None else cfg.smolgen_gen_size


def _policy_gather_index() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Index tensors that turn the (64 x 64) attention map into the 1858-entry policy.

    Returns ``(gather, plain_flat, promo_flat, promo_piece)``:

    - ``gather`` (1858,): position of each policy entry in ``cat([qk.flatten(), promo])``
      (kept as a buffer for contract tests).
    - ``plain_flat`` (1792,): ``from * 64 + to`` of each plain move (indices ``0..1792``).
    - ``promo_flat`` (66,): ``from * 64 + to`` of each under-promotion (``1792..1858``).
    - ``promo_piece`` (66,): 0 = knight, 1 = bishop, 2 = rook.
    """
    table = torch.from_numpy(_core.policy_table())  # (1858, 3): from, to, promo
    flat = table[:, 0] * 64 + table[:, 1]
    is_promo = table[:, 2] >= 0
    gather = flat.clone()
    gather[is_promo] = 64 * 64 + torch.arange(int(is_promo.sum()))
    return gather, flat[~is_promo], flat[is_promo], table[is_promo, 2]


def _rel_pos_index() -> torch.Tensor:
    """(64, 64) int64 index into a flattened 15 x 15 ``(d_rank, d_file)`` bias table."""
    sq = torch.arange(64)
    rank = sq // 8
    file = sq % 8
    dr = rank[:, None] - rank[None, :] + 7  # 0..14
    df = file[:, None] - file[None, :] + 7  # 0..14
    return dr * 15 + df


class AttentionPolicyHead(nn.Module):
    """Attention-based 1858-move policy head shared by Transformer and SE-ResNet."""

    def __init__(self, d_in: int, d_k: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, d_in), nn.SiLU())
        self.policy_q = nn.Linear(d_in, d_k)
        self.policy_k = nn.Linear(d_in, d_k)
        self.promo_offset = nn.Linear(d_in, 3)
        gather, plain_flat, promo_flat, promo_piece = _policy_gather_index()
        self.register_buffer("policy_gather", gather, persistent=False)
        self.register_buffer("plain_flat", plain_flat, persistent=False)
        self.register_buffer("promo_flat", promo_flat, persistent=False)
        self.register_buffer("promo_to", promo_flat % 64, persistent=False)
        self.register_buffer("promo_piece", promo_piece, persistent=False)
        self.scale = 1.0 / math.sqrt(d_k)

        # Start neutral: zero Q and promo offsets so gen-0 priors are exactly uniform.
        for layer in (self.policy_q, self.promo_offset):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        q, k = self.policy_q(h), self.policy_k(h)
        qk = (q @ k.transpose(1, 2)) * self.scale  # (B, 64, 64)
        qk_flat = qk.flatten(1)  # (B, 4096)
        plain = qk_flat[:, self.plain_flat]  # (B, 1792)
        offsets = self.promo_offset(h)  # (B, 64, 3)
        promo = qk_flat[:, self.promo_flat] + offsets[:, self.promo_to, self.promo_piece]
        policy = torch.cat([plain, promo], dim=1)
        assert policy.shape == (x.shape[0], POLICY_SIZE)
        return policy


class Smolgen(nn.Module):
    """Leela-style dynamic attention bias generator (BT2+).

    Compresses all 64 square tokens into a global board summary and projects it into a
    ``(B, n_heads, 64, 64)`` attention bias via a weight matrix owned once by
    :class:`Encoder` (so ``safetensors`` never sees duplicated/tied tensors).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        compress: int,
        hidden: int,
        rms_norm: bool,
        gen_size: int | None = None,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.gen_size = hidden if gen_size is None else gen_size
        self.compress = nn.Linear(d_model, compress, bias=False)
        self.dense1 = nn.Linear(64 * compress, hidden)
        self.norm1 = _make_norm(hidden, rms_norm)
        self.dense2 = nn.Linear(hidden, n_heads * self.gen_size)
        self.norm2 = _make_norm(n_heads * self.gen_size, rms_norm)

    def forward(self, x: torch.Tensor, shared_proj: nn.Linear) -> torch.Tensor:
        b = x.shape[0]
        h = self.compress(x).flatten(1)  # (B, 64 * compress)
        h = F.silu(self.norm1(self.dense1(h)))  # (B, hidden)
        h = F.silu(self.norm2(self.dense2(h)))  # (B, n_heads * gen_size)
        h = h.view(b, self.n_heads, self.gen_size)
        return shared_proj(h).view(b, self.n_heads, 64, 64)


class SelfAttention(nn.Module):
    """Multi-head self-attention with fused QKV, optional QK-Norm, 2D relative bias, and smolgen."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        qk_norm: bool = True,
        rel_pos_bias: bool = True,
        rms_norm: bool = True,
        smolgen: Smolgen | None = None,
    ) -> None:
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model {d_model} is not divisible by n_heads {n_heads}")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d_model, d_model))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * d_model))
        self.out_proj = nn.Linear(d_model, d_model)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.out_proj.bias)

        self.q_norm = _make_norm(self.d_head, rms_norm) if qk_norm else None
        self.k_norm = _make_norm(self.d_head, rms_norm) if qk_norm else None
        self.rel_pos_table = nn.Parameter(torch.zeros(n_heads, 15 * 15)) if rel_pos_bias else None
        self.smolgen = smolgen

    def forward(
        self,
        x: torch.Tensor,
        rel_pos_idx: torch.Tensor,
        smolgen_proj: nn.Linear | None = None,
    ) -> torch.Tensor:
        b, t, d = x.shape
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias)
        q, k, v = qkv.view(b, t, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        bias: torch.Tensor | None = None
        if self.rel_pos_table is not None:
            bias = self.rel_pos_table[:, rel_pos_idx].unsqueeze(0)  # (1, H, 64, 64)
        if self.smolgen is not None and smolgen_proj is not None:
            sg = self.smolgen(x, smolgen_proj)
            bias = sg if bias is None else bias + sg
        if bias is not None and bias.dtype != q.dtype:
            bias = bias.to(q.dtype)

        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return self.out_proj(y.transpose(1, 2).reshape(b, t, d))


class EncoderLayer(nn.Module):
    """Pre-norm transformer block with optional SwiGLU, QK-Norm, 2D relative bias, and smolgen."""

    def __init__(self, cfg: ModelCfg) -> None:
        super().__init__()
        smolgen = (
            Smolgen(
                cfg.d_model,
                cfg.n_heads,
                cfg.smolgen_compress,
                cfg.smolgen_hidden,
                cfg.rms_norm,
                cfg.smolgen_gen_size,
            )
            if cfg.smolgen
            else None
        )
        self.self_attn = SelfAttention(
            cfg.d_model,
            cfg.n_heads,
            qk_norm=cfg.qk_norm,
            rel_pos_bias=cfg.rel_pos_bias,
            rms_norm=cfg.rms_norm,
            smolgen=smolgen,
        )
        self.swiglu = cfg.swiglu
        self.linear1 = nn.Linear(cfg.d_model, 2 * cfg.ffn_dim if cfg.swiglu else cfg.ffn_dim)
        self.linear2 = nn.Linear(cfg.ffn_dim, cfg.d_model)
        self.norm1 = _make_norm(cfg.d_model, cfg.rms_norm)
        self.norm2 = _make_norm(cfg.d_model, cfg.rms_norm)

    def forward(
        self,
        x: torch.Tensor,
        rel_pos_idx: torch.Tensor,
        smolgen_proj: nn.Linear | None = None,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.norm1(x), rel_pos_idx, smolgen_proj)
        h = self.linear1(self.norm2(x))
        if self.swiglu:
            gate, up = h.chunk(2, dim=-1)
            h = F.silu(gate) * up
        else:
            h = F.gelu(h)
        return x + self.linear2(h)


class Encoder(nn.Module):
    def __init__(self, cfg: ModelCfg) -> None:
        super().__init__()
        self.smolgen_proj = (
            nn.Linear(smolgen_gen_size(cfg), 64 * 64, bias=False) if cfg.smolgen else None
        )
        self.layers = nn.ModuleList(EncoderLayer(cfg) for _ in range(cfg.n_layers))
        self.register_buffer("rel_pos_idx", _rel_pos_index(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, self.rel_pos_idx, self.smolgen_proj)
        return x


def _build_value_head(d_in: int, channels: int, hidden: int, out_dim: int) -> nn.Sequential:
    head = nn.Sequential(
        nn.Linear(d_in, channels),
        nn.SiLU(),
        nn.Flatten(1),
        nn.Linear(64 * channels, hidden),
        nn.SiLU(),
        nn.Linear(hidden, out_dim),
    )
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


class ChessTransformer(ChessNet):
    arch_name = "transformer"

    def __init__(self, cfg: ModelCfg) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # 1. Embedding + nonlinear piece-square interaction block.
        self.embed = nn.Linear(NUM_PLANES, d)
        self.pos = nn.Parameter(torch.randn(64, d) * 0.02)
        if cfg.input_mlp:
            self.input_norm: nn.Module | None = _make_norm(d, cfg.rms_norm)
            self.input_mlp: nn.Module | None = nn.Sequential(
                nn.Linear(d, d),
                nn.SiLU(),
                nn.Linear(d, d),
            )
        else:
            self.input_norm = None
            self.input_mlp = None

        # 2. Encoder stack.
        self.encoder = Encoder(cfg)
        self.final_norm = _make_norm(d, cfg.rms_norm)

        # 3. Attention policy head (exposes policy_gather buffer for contract tests).
        d_k = min(d, cfg.policy_head_dim)
        self.policy_head = AttentionPolicyHead(d, d_k)

        # 4. Value head (WDL logits), with SiLU activation after the per-square bottleneck.
        self.value = _build_value_head(d, VALUE_CHANNELS, cfg.value_hidden, 3)

        # 5. Optional moves-left head (predicts plies_left / 100 >= 0).
        self.moves_left = (
            nn.Sequential(
                nn.Linear(d, 8),
                nn.SiLU(),
                nn.Flatten(1),
                nn.Linear(64 * 8, cfg.value_hidden),
                nn.SiLU(),
                nn.Linear(cfg.value_hidden, 1),
                nn.Softplus(),
            )
            if cfg.moves_left_head
            else None
        )

        # 6. Optional training-only auxiliary head predicting search root_wdl.
        self.aux_root_wdl = (
            _build_value_head(d, VALUE_CHANNELS, cfg.value_hidden, 3)
            if cfg.aux_root_wdl_head
            else None
        )

    @property
    def policy_gather(self) -> torch.Tensor:
        return self.policy_head.policy_gather

    def forward(self, planes: torch.Tensor) -> NetOutput:
        # (B, 22, 8, 8) -> (B, 64, 22): token i is square i (a1 = 0).
        tokens = planes.flatten(2).transpose(1, 2)
        return self.forward_tokens(tokens)

    def forward_tokens(self, tokens: torch.Tensor) -> NetOutput:
        """Forward pass directly from ``(B, 64, 22)`` square tokens (avoids transpose)."""
        x = self.embed(tokens) + self.pos
        if self.input_norm is not None and self.input_mlp is not None:
            x = x + self.input_mlp(self.input_norm(x))
        x = self.final_norm(self.encoder(x))  # (B, 64, d)

        policy = self.policy_head(x)
        wdl = self.value(x)
        ml = self.moves_left(x).squeeze(1) if self.moves_left is not None else None
        aux = self.aux_root_wdl(x) if (self.aux_root_wdl is not None and self.training) else None
        return NetOutput(policy=policy, wdl=wdl, moves_left=ml, aux_root_wdl=aux)
