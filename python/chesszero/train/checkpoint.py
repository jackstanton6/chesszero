"""Checkpoints: one directory per generation, resumable at any point.

Layout (docs/ARCHITECTURE.md, "Checkpoint format")::

    runs/<run>/checkpoints/gen_00042/
        model.safetensors   weights only (fp32), the long-lived artefact
        config.json         ModelCfg + ENCODING_VERSION + POLICY_MAP_VERSION + ARCH_VERSION
        meta.json           generation, parent, games/samples seen, gating result,
                            created (ISO-8601 UTC, e.g. "2026-12-03T12:00:00Z")
        train_state.pt      optimiser, step, raw/EMA weights (kept for the newest 3
                            generations and the current best, for regression rollback)
    runs/<run>/state.json   {"generation": 42, "best_generation": 41, "stage": "train"}

Every file is written to a temp name and renamed into place, so a crash (or a reboot
for Windows updates) never leaves a half-written checkpoint. ``meta.json`` is written
last inside a checkpoint, so a directory without it is incomplete and ignored.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

import chesszero
from chesszero.config import ModelCfg
from chesszero.constants import (
    ARCH_VERSION,
    ENCODING_VERSION,
    NUM_PLANES,
    POLICY_MAP_VERSION,
    POLICY_SIZE,
)
from chesszero.model.base import ChessNet
from chesszero.model.registry import build_model

KEEP_TRAIN_STATES = 3


@dataclass
class Checkpoint:
    generation: int
    model: ChessNet
    meta: dict[str, Any]
    train_state: dict[str, Any] | None = None


def generation_dir(run_dir: Path, generation: int) -> Path:
    return Path(run_dir) / "checkpoints" / f"gen_{generation:05d}"


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _utc_now() -> str:
    return _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def save_checkpoint(
    run_dir: Path,
    generation: int,
    model: ChessNet,
    meta: dict[str, Any],
    train_state: dict[str, Any] | None = None,
) -> Path:
    """Write checkpoint ``generation``; return its directory.

    ``meta`` gets ``generation`` and ``created`` filled in. ``train_state`` (optimiser
    state, step, RNG states) is optional; older ones beyond the newest
    ``KEEP_TRAIN_STATES`` generations are deleted.
    """
    d = generation_dir(run_dir, generation)
    d.mkdir(parents=True, exist_ok=True)

    weights = {k: v.detach().float().cpu().contiguous() for k, v in model.state_dict().items()}
    tmp = d / "model.safetensors.tmp"
    save_file(weights, str(tmp))
    os.replace(tmp, d / "model.safetensors")

    config = dataclasses.asdict(model.cfg) | {
        "encoding_version": ENCODING_VERSION,
        "policy_map_version": POLICY_MAP_VERSION,
        "arch_version": ARCH_VERSION,
        "num_planes": NUM_PLANES,
        "policy_size": POLICY_SIZE,
        "chesszero_version": chesszero.__version__,
    }
    _atomic_write_json(d / "config.json", config)

    if train_state is not None:
        tmp = d / "train_state.pt.tmp"
        torch.save(train_state, tmp)
        os.replace(tmp, d / "train_state.pt")
        _prune_train_states(Path(run_dir))

    _atomic_write_json(d / "meta.json", {**meta, "generation": generation, "created": _utc_now()})
    return d


def _prune_train_states(run_dir: Path) -> None:
    """Keep the newest ``KEEP_TRAIN_STATES`` training states, plus the best net's: the
    loop restarts training from it after a regression (see ``loop.py``)."""
    state = read_state(run_dir) or {}
    best = state.get("best_generation")
    keep = generation_dir(run_dir, best) / "train_state.pt" if best is not None else None
    states = sorted((run_dir / "checkpoints").glob("gen_*/train_state.pt"))
    for old in states[:-KEEP_TRAIN_STATES]:
        if old != keep:
            old.unlink()


def update_meta(run_dir: Path, generation: int, **fields: Any) -> None:
    """Merge ``fields`` into an existing checkpoint's ``meta.json`` (e.g. gating result)."""
    path = generation_dir(run_dir, generation) / "meta.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta.update(fields)
    _atomic_write_json(path, meta)


def load_checkpoint(
    run_dir: Path,
    generation: int,
    with_train_state: bool = False,
    device: str | torch.device = "cpu",
) -> Checkpoint:
    """Rebuild the model from ``config.json``, load its weights (and optionally the
    training state). Rejects checkpoints made for another input or policy layout."""
    d = generation_dir(run_dir, generation)
    config = json.loads((d / "config.json").read_text(encoding="utf-8"))
    for key, expected in (
        ("encoding_version", ENCODING_VERSION),
        ("policy_map_version", POLICY_MAP_VERSION),
    ):
        if config.get(key) != expected:
            raise ValueError(f"{d}: {key} {config.get(key)}, this code expects {expected}")
    if config.get("arch_version", 1) != ARCH_VERSION:
        raise ValueError(
            f"{d}: model architecture version {config.get('arch_version', 1)}, this code "
            f"builds version {ARCH_VERSION}. Checkpoints from before Phase 4 (new layers, "
            "renamed policy/value heads) cannot be loaded: start a new run (new run.name) "
            "instead of resuming this one."
        )
    model_fields = {f.name for f in dataclasses.fields(ModelCfg)}
    model = build_model(ModelCfg(**{k: v for k, v in config.items() if k in model_fields}))
    model.load_state_dict(load_file(str(d / "model.safetensors")))
    model.to(device)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    train_state = None
    if with_train_state and (d / "train_state.pt").exists():
        # weights_only: tensors and plain containers only, no arbitrary pickled code.
        train_state = torch.load(d / "train_state.pt", map_location="cpu", weights_only=True)
    return Checkpoint(generation=generation, model=model, meta=meta, train_state=train_state)


def read_meta(run_dir: Path, generation: int) -> dict[str, Any]:
    """``meta.json`` of one checkpoint."""
    path = generation_dir(run_dir, generation) / "meta.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_metas(run_dir: Path) -> dict[int, dict[str, Any]]:
    """``meta.json`` of every complete checkpoint, by generation."""
    metas = {}
    for path in (Path(run_dir) / "checkpoints").glob("gen_*/meta.json"):
        metas[int(path.parent.name.split("_")[1])] = json.loads(path.read_text(encoding="utf-8"))
    return metas


def latest_generation(run_dir: Path) -> int | None:
    """Highest generation with a complete checkpoint (its ``meta.json`` exists)."""
    gens = [
        int(p.parent.name.split("_")[1])
        for p in (Path(run_dir) / "checkpoints").glob("gen_*/meta.json")
    ]
    return max(gens) if gens else None


def read_state(run_dir: Path) -> dict[str, Any] | None:
    path = Path(run_dir) / "state.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write_state(run_dir: Path, state: dict[str, Any]) -> None:
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    _atomic_write_json(Path(run_dir) / "state.json", state)
