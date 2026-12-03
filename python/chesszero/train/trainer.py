"""Training loop for one generation.

Steps (docs/ARCHITECTURE.md, "Training"):

1. Load the newest chunks into the :class:`~chesszero.train.buffer.ReplayBuffer`.
2. ``steps = steps_for_generation(new_samples, batch_size, target_sample_reuse)``.
3. For each step: sample a batch, unpack planes, forward under
   ``torch.autocast(dtype=torch.bfloat16)`` (Blackwell supports bf16 natively, so no
   GradScaler is needed), compute :func:`~chesszero.train.loss.chesszero_loss`,
   backward, clip gradients, AdamW step, LR schedule (linear warm-up, then constant;
   manual drops by editing the config and resuming).
4. Log metrics every N steps; save a checkpoint at the end (and every ~10 minutes so a
   crash loses little work).
"""

from __future__ import annotations

from pathlib import Path

from chesszero.config import Config


def train_generation(cfg: Config, run_dir: Path, generation: int) -> Path:
    """Train generation ``generation + 1`` from ``generation``; return its checkpoint dir.

    TODO(phase2)
    """
    raise NotImplementedError("phase 2: training loop")
