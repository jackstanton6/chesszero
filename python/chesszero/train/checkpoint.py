"""Checkpoints: one directory per generation, resumable at any point.

Layout (docs/ARCHITECTURE.md, "Checkpoint format")::

    runs/<run>/checkpoints/gen_00042/
        model.safetensors   weights only (fp32), the long-lived artefact
        config.json         ModelCfg + ENCODING_VERSION + POLICY_MAP_VERSION
        meta.json           generation, parent, games/samples seen, gating result,
                            created (ISO-8601 UTC, e.g. "2026-12-03T12:00:00Z")
        train_state.pt      optimiser, LR scheduler, step, RNG states (kept for the
                            newest 3 generations only)
    runs/<run>/state.json   {"generation": 42, "best_generation": 41, "stage": "train"}

Every file is written to a temp name and renamed into place, so a crash (or a reboot
for Windows updates) never leaves a half-written checkpoint. ``state.json`` is written
last; on restart the loop resumes from the stage it records.
"""

from __future__ import annotations

from pathlib import Path

from chesszero.model.base import ChessNet


def generation_dir(run_dir: Path, generation: int) -> Path:
    return run_dir / "checkpoints" / f"gen_{generation:05d}"


def save_checkpoint(run_dir: Path, generation: int, model: ChessNet, **train_state: object) -> Path:
    """TODO(phase2): write the files above atomically; prune old train_state.pt files."""
    raise NotImplementedError("phase 2: save checkpoint")


def load_checkpoint(run_dir: Path, generation: int, with_train_state: bool = False) -> object:
    """TODO(phase2): rebuild the model from config.json and load weights (and state)."""
    raise NotImplementedError("phase 2: load checkpoint")
