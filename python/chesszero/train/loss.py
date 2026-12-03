"""The AlphaZero loss, with a WDL value head.

For a batch of positions with search policy pi, game outcome z (as a one-hot W/D/L
vector) and network outputs p (policy logits) and v (WDL logits)::

    L = CE(pi, softmax(p masked to legal moves))        # policy: imitate the search
      + c_v  * CE(z_wdl, softmax(v))                    # value: predict the result
      + c_ml * Huber(moves_left_pred, plies_left)       # optional moves-left head
      (+ weight decay, applied by AdamW, not here)

Notes
-----
- **Masking**: illegal moves get logit -inf before the softmax, so the net never wastes
  capacity on them. The legal set comes from the stored policy entries (all legal moves
  are stored, zero-visit ones with probability 0).
- **Soft targets**: ``F.cross_entropy`` accepts probability targets directly.
- **Value target mixing** (optional, ``train.value_q_mix``): target =
  (1 - lambda) * z + lambda * root_wdl. Reduces noise from lucky/unlucky game results;
  0 reproduces AlphaZero.
- Log policy entropy and KL(pi || p) as well: they are the first things to look at
  when learning stalls.
"""

from __future__ import annotations

import torch

from chesszero.model.base import NetOutput


def chesszero_loss(
    out: NetOutput,
    batch: dict[str, torch.Tensor],
    value_weight: float = 1.0,
    moves_left_weight: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return ``(total_loss, metrics)``.

    ``batch`` keys: ``policy`` (B, 1858) target probs, ``legal_mask`` (B, 1858) bool,
    ``wdl`` (B, 3) target probs, ``plies_left`` (B,) float.

    TODO(phase2)
    """
    raise NotImplementedError("phase 2: policy + value loss")
