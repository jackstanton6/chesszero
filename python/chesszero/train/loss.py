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

    Computed in float32 even under bf16 autocast: log-softmax over 1858 entries loses
    too much precision in bf16.

    Metrics (all batch means):

    - ``policy_loss`` = CE(pi, p). It can never drop below the entropy of the targets
      themselves, so it is hard to read alone; ``policy_kl`` = CE - H(pi) is the part
      the network can still remove (0 = it reproduces the search exactly).
    - ``policy_entropy``: entropy of the network's own policy. Collapsing towards 0 early
      means over-confidence; staying near ln(#legal) means it learned nothing.
    - ``value_accuracy``: argmax of predicted W/D/L equals argmax of the target.
    """
    target_pi = batch["policy"]
    legal = batch["legal_mask"]
    logits = out.policy.float().masked_fill(~legal, float("-inf"))
    log_p = torch.log_softmax(logits, dim=1)
    # 0 * -inf would be NaN: illegal entries contribute exactly 0 by construction.
    log_p_legal = torch.where(legal, log_p, torch.zeros_like(log_p))
    policy_loss = -(target_pi * log_p_legal).sum(dim=1).mean()

    log_v = torch.log_softmax(out.wdl.float(), dim=1)
    value_loss = -(batch["wdl"] * log_v).sum(dim=1).mean()

    total = policy_loss + value_weight * value_loss
    metrics: dict[str, float] = {}
    if out.moves_left is not None and moves_left_weight > 0:
        ml = torch.nn.functional.huber_loss(
            out.moves_left.float(), batch["plies_left"].float(), delta=10.0
        )
        total = total + moves_left_weight * ml
        metrics["moves_left_loss"] = ml.item()

    with torch.no_grad():
        p = log_p_legal.exp() * legal
        target_entropy = -(target_pi * torch.log(target_pi.clamp_min(1e-12))).sum(1).mean()
        metrics.update(
            loss=total.item(),
            policy_loss=policy_loss.item(),
            value_loss=value_loss.item(),
            policy_kl=(policy_loss - target_entropy).item(),
            policy_entropy=-(p * log_p_legal).sum(1).mean().item(),
            value_accuracy=(out.wdl.argmax(1) == batch["wdl"].argmax(1)).float().mean().item(),
        )
    return total, metrics
