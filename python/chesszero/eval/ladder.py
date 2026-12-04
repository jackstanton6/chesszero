"""Rating ladder: Elo for every rated generation, via Ordo.

Every ``ladder.every_n_generations`` generations, the new checkpoint joins the ladder:
it plays ``games_per_pair`` games against ``opponents_per_entrant`` existing members
(the nearest in generation/Elo, plus generation 0). All ladder games go to
``runs/<run>/ladder/games.pgn``; Ordo (external GPL-3.0 program,
https://github.com/michiguel/Ordo) fits ratings to all of them at once, with generation 0
anchored at Elo 0, and :func:`write_progress_json` writes ``ladder/progress.json`` for
the desktop app.
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import torch

from chesszero.config import Config
from chesszero.eval.match import play_match
from chesszero.inference import PIPELINE_DEPTH, InferenceNet
from chesszero.selfplay.driver import inference_dtype
from chesszero.train.checkpoint import load_checkpoint, load_metas


def player_name(generation: int) -> str:
    return f"gen_{generation:05d}"


def _parse_generation(name: str) -> int | None:
    m = re.fullmatch(r"gen_(\d+)", name.strip())
    return int(m.group(1)) if m else None


def run_ordo(
    pgn: Path,
    ordo_path: str,
    out_csv: Path,
    anchor: str = "gen_00000",
    simulations: int = 200,
) -> None:
    """Run external ``ordo`` binary on ``pgn`` and write ratings CSV to ``out_csv``."""
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_csv = out_csv.with_name(out_csv.name + ".tmp")
    cmd = [
        ordo_path,
        "-p",
        str(pgn),
        "-a",
        "0",
        "-A",
        anchor,
        "-W",
        "-n",
        str(os.cpu_count() or 1),
        "-s",
        str(simulations),
        "-c",
        str(tmp_csv),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    os.replace(tmp_csv, out_csv)


def write_progress_json(
    ratings_csv: Path,
    out_json: Path,
    *,
    metas: dict[int, dict[str, Any]] | None = None,
    anchor: str = "gen_00000 = 0",
    reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert Ordo's CSV into ``progress.json`` (ARCHITECTURE §13.4)."""
    entries: list[dict[str, Any]] = []
    with open(ratings_csv, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = (row.get("PLAYER") or row.get("Player") or "").strip()
            gen = _parse_generation(name)
            if gen is None:
                continue
            elo = float(row.get("RATING") or row.get("Rating") or 0.0)
            err_raw = row.get("ERROR") or row.get("Error") or "0.0"
            try:
                err = float(err_raw)
            except ValueError:
                err = 0.0
            meta = (metas or {}).get(gen, {})
            entries.append(
                {
                    "generation": gen,
                    "elo": round(elo, 1),
                    "ci95": round(1.96 * err, 1),
                    "games_seen": int(meta.get("games_total", 0)),
                }
            )
    entries.sort(key=lambda e: e["generation"])
    payload: dict[str, Any] = {
        "anchor": anchor,
        "updated": _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "entries": entries,
    }
    if reference is not None:
        payload["reference"] = reference
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_json.with_name(out_json.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, out_json)
    return payload


def select_opponents(entrant: int, existing: list[int], k: int) -> list[int]:
    """Choose up to ``k`` opponents: generation 0 plus the nearest rated generations."""
    pool = sorted(g for g in existing if g != entrant)
    if len(pool) <= k:
        return pool
    chosen: list[int] = []
    if 0 in pool:
        chosen.append(0)
    remaining = sorted(
        (g for g in pool if g not in chosen),
        key=lambda g: abs(g - entrant),
    )
    chosen.extend(remaining[: max(0, k - len(chosen))])
    return sorted(chosen)


def _played_pairs(pgn_path: Path) -> set[tuple[int, int]]:
    """Pairs ``(min_gen, max_gen)`` that already have games in ``pgn_path``."""
    if not pgn_path.exists():
        return set()
    pairs: set[tuple[int, int]] = set()
    white: int | None = None
    for line in pgn_path.read_text(encoding="utf-8").splitlines():
        if line.startswith('[White "'):
            white = _parse_generation(line.split('"')[1])
        elif line.startswith('[Black "'):
            black = _parse_generation(line.split('"')[1])
            if white is not None and black is not None:
                pairs.add((min(white, black), max(white, black)))
            white = None
    return pairs


def run_ladder(cfg: Config, run_dir: Path) -> dict[str, Any]:
    """Rate every ``every_n_generations`` checkpoint with incremental gauntlets + Ordo."""
    run_dir = Path(run_dir)
    ladder_dir = run_dir / "ladder"
    ladder_dir.mkdir(parents=True, exist_ok=True)
    pgn_path = ladder_dir / "games.pgn"
    csv_path = ladder_dir / "ratings.csv"
    json_path = ladder_dir / "progress.json"

    metas = load_metas(run_dir)
    step = max(1, cfg.ladder.every_n_generations)
    entrants = sorted(g for g in metas if g == 0 or g % step == 0)
    if len(entrants) < 2:
        raise ValueError(f"need at least 2 ladder entrants in {run_dir}, found {entrants}")

    played = _played_pairs(pgn_path)
    device = torch.device(cfg.run.device)
    dtype = inference_dtype(cfg, device)
    root_fpu = (
        cfg.search.fpu_reduction
        if cfg.gating.root_fpu_reduction is None
        else cfg.gating.root_fpu_reduction
    )
    search_kw = {
        "cpuct_init": cfg.search.cpuct_init,
        "cpuct_base": cfg.search.cpuct_base,
        "fpu_reduction": cfg.search.fpu_reduction,
        "root_fpu_reduction": root_fpu,
        "dynamic_fpu": cfg.search.dynamic_fpu,
        "max_leaves_per_tree": cfg.search.max_leaves_per_tree,
    }

    # Build one reusable compiled pair of InferenceNets across all ladder matches.
    pair_step = 2 * PIPELINE_DEPTH
    pair_games = -(-cfg.ladder.games_per_pair // pair_step) * pair_step
    in_flight = -(-cfg.selfplay.concurrent_games // PIPELINE_DEPTH)
    max_batch = in_flight + min(in_flight, pair_games // PIPELINE_DEPTH)
    nets: tuple[InferenceNet, InferenceNet] | None = None

    rated_so_far: list[int] = [entrants[0]]
    for entrant in entrants[1:]:
        opponents = select_opponents(entrant, rated_so_far, cfg.ladder.opponents_per_entrant)
        model_a = load_checkpoint(run_dir, entrant, device=device).model
        for opp in opponents:
            pair = (min(entrant, opp), max(entrant, opp))
            if pair in played:
                continue
            model_b = load_checkpoint(run_dir, opp, device=device).model
            if nets is None:
                nets = (
                    InferenceNet(
                        model_a,
                        device,
                        dtype,
                        max_batch=max_batch,
                        compile=cfg.selfplay.compile_inference,
                        fp8=cfg.selfplay.fp8_inference,
                    ),
                    InferenceNet(
                        model_b,
                        device,
                        dtype,
                        max_batch=max_batch,
                        compile=cfg.selfplay.compile_inference,
                        fp8=cfg.selfplay.fp8_inference,
                    ),
                )
            pair_pgn = ladder_dir / f"pair_{entrant:05d}_vs_{opp:05d}.pgn"
            res = play_match(
                model_a,
                model_b,
                games=cfg.ladder.games_per_pair,
                sims=cfg.ladder.sims,
                seed=(cfg.run.seed * 997 + entrant * 31 + opp) % 2**63,
                device=device,
                dtype=dtype,
                compile=cfg.selfplay.compile_inference,
                fp8=cfg.selfplay.fp8_inference,
                opening_plies=cfg.gating.opening_plies,
                max_plies=cfg.selfplay.max_plies,
                concurrency=cfg.selfplay.concurrent_games,
                search=search_kw,
                pgn_path=pair_pgn,
                name_a=player_name(entrant),
                name_b=player_name(opp),
                nets=nets,
            )
            with open(pgn_path, "a", encoding="utf-8") as out:
                out.write(pair_pgn.read_text(encoding="utf-8"))
            played.add(pair)
            print(
                f"[ladder] {player_name(entrant)} vs {player_name(opp)}: "
                f"+{res.wins} ={res.draws} -{res.losses} ({100 * res.score:.1f}%)",
                flush=True,
            )
        rated_so_far.append(entrant)

    run_ordo(pgn_path, cfg.ladder.ordo_path, csv_path, anchor=player_name(0))
    return write_progress_json(csv_path, json_path, metas=metas)
