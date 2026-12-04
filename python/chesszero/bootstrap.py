"""Start a run with a bigger network from an existing run's self-play games.

A bigger network learns more per game but costs more per game, and from random weights it
would spend its first hours relearning what the smaller net already knows. KataGo and
Leela handle a size change the same way: train the new net on the existing replay data,
then let it carry on with self-play. It is still pure zero (the data is this project's own
self-play, no human games or engines), and the new run continues the old one's sample
count, so its replay window starts full instead of empty.

``bootstrap_run``:

1. hard-links the source run's ``selfplay/gen_*`` chunks into the new run (no copy; the
   files are never modified);
2. saves a fresh, seeded network as a placeholder for the source's newest data
   generation ``G`` (meta: the source's game and sample counts before ``G``);
3. trains it with the ordinary trainer on the replay window for ``passes`` passes
   (warm-up, EMA, value-Q mix as configured), giving checkpoint ``G + 1``;
4. deletes the placeholder and points ``state.json`` at ``G + 1`` (self-play next).

Gating, the ladder and the self-play Elo of the new run start at ``G + 1``; the Stockfish
anchor (``chesszero anchor``) compares it with the source run on a common scale.
"""

from __future__ import annotations

import math
import os
import shutil
from pathlib import Path
from typing import Any

import torch

from chesszero.config import Config
from chesszero.data.format import list_generation_chunks
from chesszero.metrics import MetricLogger
from chesszero.model import build_model
from chesszero.train.buffer import window_size
from chesszero.train.checkpoint import (
    generation_dir,
    load_metas,
    read_state,
    save_checkpoint,
    update_meta,
    write_state,
)
from chesszero.train.trainer import train_generation


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:  # another drive, or a filesystem without hard links
        shutil.copy2(src, dst)


def link_selfplay(source: Path, target: Path) -> list[int]:
    """Hard-link every complete chunk (``.npz`` + its PGN) of ``source/selfplay`` into
    ``target/selfplay``; return the generations that had chunks."""
    gens = []
    for gen_dir in sorted((source / "selfplay").glob("gen_*")):
        chunks = list_generation_chunks(gen_dir)
        if not chunks:
            continue
        gens.append(int(gen_dir.name.split("_")[1]))
        for npz in chunks:
            _link_or_copy(npz, target / "selfplay" / gen_dir.name / npz.name)
            pgn = npz.with_name(npz.name.replace("chunk_", "games_").replace(".npz", ".pgn"))
            if pgn.exists():
                _link_or_copy(pgn, target / "selfplay" / gen_dir.name / pgn.name)
    return gens


def bootstrap_run(
    cfg: Config,
    run_dir: Path,
    source: Path,
    *,
    passes: float = 4.0,
    steps: int | None = None,
    logger: MetricLogger | None = None,
) -> dict[str, Any]:
    """Create ``run_dir`` with a net trained on ``source``'s self-play data; returns the
    new checkpoint's meta. Refuses to touch a run that already exists."""
    run_dir, source = Path(run_dir), Path(source)
    if read_state(run_dir) is not None or (run_dir / "checkpoints").exists():
        raise FileExistsError(f"{run_dir} already has a run; bootstrap needs a new run.name")
    src_metas = load_metas(source)
    # Check the source before touching the destination, so a refused bootstrap leaves
    # nothing behind.
    data_gens = [
        int(d.name.split("_")[1])
        for d in sorted((source / "selfplay").glob("gen_*"))
        if list_generation_chunks(d)
    ]
    if not data_gens:
        raise FileNotFoundError(f"no self-play chunks in {source / 'selfplay'}")
    if data_gens[-1] not in src_metas:
        raise FileNotFoundError(
            f"{source} has data for generation {data_gens[-1]} but no checkpoint"
        )
    gens = link_selfplay(source, run_dir)
    last = gens[-1]
    before = src_metas[last]  # counts of everything up to (not including) gen `last`

    torch.manual_seed(cfg.run.seed)
    placeholder = {
        "parent": None,
        "games_total": int(before.get("games_total", 0)),
        "samples_total": int(before.get("samples_total", 0)),
        "train_steps_total": 0,
    }
    save_checkpoint(run_dir, last, build_model(cfg.model), placeholder)
    if steps is None:
        window = window_size(placeholder["samples_total"], cfg.train.window)
        steps = max(1, math.ceil(passes * window / cfg.train.batch_size))
    print(
        f"[bootstrap] training a fresh {cfg.model.arch} on {source.name}'s games "
        f"(generations {gens[0]}..{last}) for {steps} steps",
        flush=True,
    )
    result = train_generation(cfg, run_dir, last, logger=logger, steps=steps)
    shutil.rmtree(generation_dir(run_dir, last))
    new_gen = last + 1
    info = {
        "source": str(source),
        "source_best_generation": (read_state(source) or {}).get("best_generation"),
        "data_generations": [gens[0], last],
        "steps": steps,
    }
    # val_metrics were measured on the random placeholder before training: meaningless here.
    update_meta(run_dir, new_gen, parent=None, bootstrap=info, val_metrics={})
    write_state(run_dir, {"generation": new_gen, "best_generation": new_gen, "stage": "selfplay"})
    m = result.metrics
    print(
        f"[bootstrap] gen {new_gen}: policy {m['policy_loss']:.3f}, value {m['value_loss']:.3f} "
        f"on a {result.window_samples}-sample window",
        flush=True,
    )
    return load_metas(run_dir)[new_gen]
