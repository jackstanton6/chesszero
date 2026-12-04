"""Rating ladder: self-play Elo for every rated generation from many opponents.

Gating alone gives each net one opponent (its predecessor), so its Elo is a chain whose
errors add up. Every ``ladder.every_n_generations`` generations, the new checkpoint joins
the ladder: it plays ``games_per_pair`` games against ``opponents_per_entrant`` existing
members (the nearest in generation, plus generation 0). Results go to
``ladder/pairs.json`` and every game to ``ladder/games.pgn``; ``eval.progress`` fits all
gating and ladder games together (``eval.rating``, maximum likelihood, generation 0 = 0)
and writes ``progress.json`` for the desktop app. This replaced the external Ordo program.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from chesszero.config import Config
from chesszero.eval.match import play_match
from chesszero.eval.progress import ladder_pairings, record_ladder_pair, write_progress
from chesszero.eval.rating import player_name
from chesszero.inference import PIPELINE_DEPTH, InferenceNet
from chesszero.loop import search_settings
from chesszero.selfplay.driver import inference_dtype
from chesszero.train.checkpoint import load_checkpoint, load_metas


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


def run_ladder(cfg: Config, run_dir: Path) -> dict[str, Any]:
    """Rate every ``every_n_generations`` checkpoint with incremental gauntlets."""
    run_dir = Path(run_dir)
    ladder_dir = run_dir / "ladder"
    ladder_dir.mkdir(parents=True, exist_ok=True)
    pgn_path = ladder_dir / "games.pgn"

    metas = load_metas(run_dir)
    step = max(1, cfg.ladder.every_n_generations)
    entrants = sorted(g for g in metas if g == 0 or g % step == 0)
    if len(entrants) < 2:
        raise ValueError(f"need at least 2 ladder entrants in {run_dir}, found {entrants}")

    played = {tuple(sorted((int(p.a[4:]), int(p.b[4:])))) for p in ladder_pairings(run_dir)}
    device = torch.device(cfg.run.device)
    dtype = inference_dtype(cfg, device)
    search_kw = search_settings(cfg, for_match=True)  # same settings as gating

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
            record_ladder_pair(run_dir, entrant, opp, res.wins, res.draws, res.losses)
            played.add(pair)
            print(
                f"[ladder] {player_name(entrant)} vs {player_name(opp)}: "
                f"+{res.wins} ={res.draws} -{res.losses} ({100 * res.score:.1f}%)",
                flush=True,
            )
        rated_so_far.append(entrant)

    return write_progress(run_dir)
