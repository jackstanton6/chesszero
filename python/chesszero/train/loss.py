"""The AlphaZero loss, with WDL value head, normalized moves-left head and optional
auxiliary ``root_wdl`` head.

For a batch of positions with search policy pi, game outcome z (as a one-hot W/D/L
vector), search root value ``root_wdl``, and network outputs p (policy logits) and v
(WDL logits)::

    L = CE(pi, softmax(p masked to legal moves))                # policy: imitate search
      + c_v   * CE(z_wdl, softmax(v))                           # value: predict result
      + c_aux * CE(root_wdl, softmax(v_aux))                    # optional aux trunk head
      + c_ml  * Huber(moves_left_pred, plies_left / 100.0)      # optional moves-left head
      (+ weight decay, applied by AdamW, not here)

Notes
-----
- **Masking**: illegal moves get logit -inf before softmax, so the net never wastes
  capacity on them.
- **Moves-left scaling**: targets are scaled to ``plies_left / 100.0`` (typical values
  0.0-2.0) with ``delta=0.2``, keeping MLH gradients balanced alongside policy and value.
- **Zero-sync training**: :func:`chesszero_loss_tensors` returns GPU metric tensors so the
  training loop can accumulate across steps and call ``.item()`` only at logging steps.
"""

from __future__ import annotations

import torch

from chesszero.model.base import NetOutput

MOVES_LEFT_SCALE = 100.0
"""Divisor for ``plies_left`` so the moves-left target is O(1)."""


def chesszero_loss_tensors(
    out: NetOutput,
    batch: dict[str, torch.Tensor],
    value_weight: float = 1.0,
    moves_left_weight: float = 0.1,
    aux_root_wdl_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return ``(total_loss, metric_tensors)`` without forcing a CUDA-CPU sync."""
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
    metrics: dict[str, torch.Tensor] = {}

    if out.aux_root_wdl is not None and aux_root_wdl_weight > 0 and "root_wdl" in batch:
        log_aux = torch.log_softmax(out.aux_root_wdl.float(), dim=1)
        aux_loss = -(batch["root_wdl"] * log_aux).sum(dim=1).mean()
        total = total + aux_root_wdl_weight * aux_loss
        metrics["aux_root_wdl_loss"] = aux_loss.detach()

    if out.moves_left is not None and moves_left_weight > 0:
        ml_target = batch["plies_left"].float() * (1.0 / MOVES_LEFT_SCALE)
        ml = torch.nn.functional.huber_loss(out.moves_left.float(), ml_target, delta=0.2)
        total = total + moves_left_weight * ml
        metrics["moves_left_loss"] = ml.detach()

    with torch.no_grad():
        p = log_p_legal.exp() * legal
        target_entropy = -(target_pi * torch.log(target_pi.clamp_min(1e-12))).sum(1).mean()
        metrics["loss"] = total.detach()
        metrics["policy_loss"] = policy_loss.detach()
        metrics["value_loss"] = value_loss.detach()
        metrics["policy_kl"] = (policy_loss - target_entropy).detach()
        metrics["policy_entropy"] = -(p * log_p_legal).sum(1).mean().detach()
        metrics["value_accuracy"] = (out.wdl.argmax(1) == batch["wdl"].argmax(1)).float().mean()
    return total, metrics


def chesszero_loss(
    out: NetOutput,
    batch: dict[str, torch.Tensor],
    value_weight: float = 1.0,
    moves_left_weight: float = 0.1,
    aux_root_wdl_weight: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return ``(total_loss, scalar_metrics)`` (Python floats)."""
    total, tensors = chesszero_loss_tensors(
        out,
        batch,
        value_weight=value_weight,
        moves_left_weight=moves_left_weight,
        aux_root_wdl_weight=aux_root_wdl_weight,
    )
    return total, {k: float(v.item()) for k, v in tensors.items()}
