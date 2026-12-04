"""SE-ResNet fallback (KataGo / Leela style), behind the same ChessNet interface.

Control arm for the Phase 4 transformer-vs-ResNet bake-off (docs/PLAN.md §4.3).

Architecture (default 10 blocks x 128 filters, ~3.4 M params):

1. Input conv 3x3, 22 -> F channels, BatchNorm, SiLU.
2. ``resnet_blocks`` residual blocks:
   ``[Conv3x3 -> BN -> SiLU -> Conv3x3 -> BN -> SE(avg+max pool, scale+bias) -> +skip -> SiLU]``
3. Policy head: attention policy head over the 64 spatial tokens (avoids the 3.8 M-param
   FC bottleneck of ``Linear(2048, 1858)`` and shares the exact 1858-move gather).
4. Value head: ``Conv1x1(F -> 32) -> BN -> SiLU -> Flatten(2048) -> Linear(2048, vh)
   -> SiLU -> Linear(vh, 3)`` WDL logits.
5. Optional ``moves_left`` and training-only ``aux_root_wdl`` heads.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from chesszero.config import ModelCfg
from chesszero.constants import NUM_PLANES
from chesszero.model.base import ChessNet, NetOutput
from chesszero.model.transformer import VALUE_CHANNELS, AttentionPolicyHead


class SqueezeExcite(nn.Module):
    """Leela/KataGo Squeeze-and-Excitation with global average + max pooling and scale+bias."""

    def __init__(self, channels: int, se_channels: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(channels * 2, se_channels)
        self.fc2 = nn.Linear(se_channels, channels * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=(2, 3))
        mx = x.amax(dim=(2, 3))
        h = F.silu(self.fc1(torch.cat([avg, mx], dim=1)))
        scale, bias = self.fc2(h).chunk(2, dim=1)
        return x * torch.sigmoid(scale)[:, :, None, None] + bias[:, :, None, None]


class SEResBlock(nn.Module):
    def __init__(self, filters: int, se_channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(filters, filters, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(filters)
        self.conv2 = nn.Conv2d(filters, filters, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(filters)
        self.se = SqueezeExcite(filters, se_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return F.silu(x + h)


def _conv_value_head(filters: int, channels: int, hidden: int, out_dim: int) -> nn.Sequential:
    head = nn.Sequential(
        nn.Conv2d(filters, channels, kernel_size=1, bias=False),
        nn.BatchNorm2d(channels),
        nn.SiLU(),
        nn.Flatten(1),
        nn.Linear(64 * channels, hidden),
        nn.SiLU(),
        nn.Linear(hidden, out_dim),
    )
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


class ChessResNet(ChessNet):
    arch_name = "resnet"

    def __init__(self, cfg: ModelCfg) -> None:
        super().__init__()
        self.cfg = cfg
        f = cfg.resnet_filters
        se = max(8, min(cfg.resnet_se_channels, f))

        self.stem = nn.Sequential(
            nn.Conv2d(NUM_PLANES, f, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(f),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(*(SEResBlock(f, se) for _ in range(cfg.resnet_blocks)))

        d_k = min(f, cfg.policy_head_dim)
        self.policy_head = AttentionPolicyHead(f, d_k)
        self.value = _conv_value_head(f, VALUE_CHANNELS, cfg.value_hidden, 3)

        self.moves_left = (
            nn.Sequential(
                nn.Conv2d(f, 8, kernel_size=1, bias=False),
                nn.BatchNorm2d(8),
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
        self.aux_root_wdl = (
            _conv_value_head(f, VALUE_CHANNELS, cfg.value_hidden, 3)
            if cfg.aux_root_wdl_head
            else None
        )

    @property
    def policy_gather(self) -> torch.Tensor:
        return self.policy_head.policy_gather

    def forward(self, planes: torch.Tensor) -> NetOutput:
        h = self.blocks(self.stem(planes))  # (B, F, 8, 8)
        tokens = h.flatten(2).transpose(1, 2)  # (B, 64, F)
        policy = self.policy_head(tokens)
        wdl = self.value(h)
        ml = self.moves_left(h).squeeze(1) if self.moves_left is not None else None
        aux = self.aux_root_wdl(h) if (self.aux_root_wdl is not None and self.training) else None
        return NetOutput(policy=policy, wdl=wdl, moves_left=ml, aux_root_wdl=aux)
