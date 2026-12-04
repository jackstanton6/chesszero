"""Maximum-likelihood ratings, the Stockfish anchor driver and progress.json (Phase 4.2/4.5)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

from chesszero.eval.elo import elo_diff, elo_stderr
from chesszero.eval.rating import Pairing, fit_ratings

pytestmark = pytest.mark.phase(4)

FAKE_UCI = """
import sys
from chesszero import _core
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
fen = START
for line in sys.stdin:
    cmd = line.split()
    if not cmd:
        continue
    if cmd[0] == "uci":
        print("id name fake\\nuciok", flush=True)
    elif cmd[0] == "isready":
        print("readyok", flush=True)
    elif cmd[0] == "position":
        fen = START
        if "moves" in cmd:
            for m in cmd[cmd.index("moves") + 1:]:
                fen = _core.fen_after(fen, m)
    elif cmd[0] == "go":
        print("bestmove " + sorted(_core.legal_moves(fen))[0], flush=True)
    elif cmd[0] == "quit":
        break
"""


def test_two_players_match_the_elo_formula() -> None:
    # 70 wins, 20 draws, 10 losses = 80%: no prior, so the fit is exactly elo_diff(0.8).
    r = fit_ratings([Pairing("a", "b", 70, 20, 10)], {"b": 0.0}, prior_draws=0)
    assert r["a"].elo == pytest.approx(elo_diff(0.8), abs=1e-6)
    assert r["b"].stderr == 0.0 and r["a"].games == 100
    # Without draws the binomial model's error equals the per-game delta-method one.
    no_draws = fit_ratings([Pairing("a", "b", 80, 0, 20)], {"b": 0.0}, prior_draws=0)["a"]
    assert no_draws.stderr == pytest.approx(elo_stderr(80, 0, 20), rel=1e-6)


def test_joint_fit_uses_every_opponent_and_handles_reversed_pairings() -> None:
    # c scores 50% against two anchors 200 apart: it sits halfway between them.
    pairs = [Pairing("c", "lo", 50, 0, 50), Pairing("hi", "c", 50, 0, 50)]
    r = fit_ratings(pairs, {"lo": 1500.0, "hi": 1700.0}, prior_draws=0)
    assert r["c"].elo == pytest.approx(1600.0, abs=0.5)
    # Repeated pairings merge; a transitive chain a > b > c is respected.
    chain = [
        Pairing("a", "b", 30, 0, 10),
        Pairing("a", "b", 30, 0, 10),
        Pairing("b", "c", 60, 0, 20),
    ]
    r = fit_ratings(chain, {"c": 0.0}, prior_draws=0)
    assert r["a"].elo > r["b"].elo > 0.0
    assert r["a"].games == 80 and r["b"].games == 160


def test_prior_keeps_perfect_scores_finite_and_disconnected_players_raise() -> None:
    r = fit_ratings([Pairing("a", "b", 20, 0, 0)], {"b": 0.0})
    assert math.isfinite(r["a"].elo) and 300 < r["a"].elo < 1000
    with pytest.raises(ValueError, match="anchor"):
        fit_ratings([Pairing("a", "b", 5, 0, 5), Pairing("c", "d", 5, 0, 5)], {"a": 0.0})


def test_anchor_levels_follow_the_estimate() -> None:
    from chesszero.eval.anchor import LevelResult, fit_anchor, next_level

    assert next_level(1612) == 1600 and next_level(900) == 1320 and next_level(4000) == 3190
    rating = fit_anchor([LevelResult(1500, 30, 0, 10), LevelResult(1700, 10, 0, 30)])
    assert rating.elo == pytest.approx(1600.0, abs=1.0) and rating.ci95 > 0


def test_anchor_plays_paired_games_against_a_uci_engine(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from chesszero.config import ModelCfg
    from chesszero.eval.anchor import run_anchor
    from chesszero.inference import InferenceNet
    from chesszero.model import build_model

    script = tmp_path / "fake_uci.py"
    script.write_text(FAKE_UCI, encoding="utf-8")
    torch.manual_seed(0)
    model = build_model(ModelCfg(d_model=32, n_layers=1, n_heads=2, ffn_dim=64))
    net = InferenceNet(model, "cpu", None, max_batch=8, slots=1)
    games_path = tmp_path / "anchor.jsonl"
    lines: list[str] = []
    result = run_anchor(
        net.evaluate,
        engine_path=[sys.executable, str(script)],
        games=8,
        round_games=4,
        nodes=4,
        movetime_ms=1,
        start_elo=1500,
        max_plies=40,
        engines=2,
        games_path=games_path,
        log=lines.append,
        max_batch=net.max_batch,  # 8 positions; 8-leaf batches get split
    )
    assert result.games == 8 and sum(lv.games for lv in result.levels) == 8
    assert result.levels[0].elo >= 1320 and len(lines) == 3  # header + one line per round
    rows = [json.loads(line) for line in games_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 8
    assert [r["net_white"] for r in rows[:2]] == [True, False]
    assert rows[0]["moves"][:8] == rows[1]["moves"][:8]  # same opening, colours swapped
    assert all(r["result"] in ("1-0", "0-1", "1/2-1/2") for r in rows)


def test_progress_json_has_both_scales(tmp_path: Path) -> None:
    from chesszero.eval.anchor import AnchorResult, LevelResult
    from chesszero.eval.progress import record_anchor, record_ladder_pair, write_progress

    run = tmp_path / "run"
    for gen, gating in (
        (0, None),
        (1, {"opponent": 0, "w": 80, "d": 0, "l": 20}),
        (2, {"opponent": 1, "w": 60, "d": 0, "l": 40}),
    ):
        d = run / "checkpoints" / f"gen_{gen:05d}"
        d.mkdir(parents=True)
        meta = {"games_total": 1000 * gen, **({"gating": gating} if gating else {})}
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        (d / "model.safetensors").write_bytes(b"")
    record_ladder_pair(run, 2, 0, 90, 0, 10)
    record_anchor(run, 2, AnchorResult(1650.0, 80.0, 200, 800, 100, [LevelResult(1650, 50)]))
    payload = write_progress(run)
    assert json.loads((run / "progress.json").read_text(encoding="utf-8")) == payload
    elo = {e["generation"]: e["elo"] for e in payload["entries"]}
    assert elo[0] == 0.0 and 0 < elo[1] < elo[2]
    assert payload["entries"][2]["games_seen"] == 2000
    assert payload["anchored"][0]["generation"] == 2 and payload["anchored"][0]["elo"] == 1650.0


def test_history_aware_outcome_and_search() -> None:
    from chesszero import _core

    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    shuffle = ["g1f3", "g8f6", "f3g1", "f6g8"] * 2
    assert _core.game_outcome(start, shuffle) == "threefold_repetition"
    assert _core.game_outcome(start) is None  # a bare FEN has no history
    ps = _core.PositionSearch([start], 8, leaves_per_search=4, moves=[shuffle[:7]])
    pieces, _ = ps.prepare_batch()
    assert len(pieces) == 1  # the root is evaluated alone, before leaves can spread
    with pytest.raises(ValueError, match="entries"):
        _core.PositionSearch([start, start], 8, moves=[[]])


def test_uci_read_times_out_instead_of_hanging(tmp_path: Path) -> None:
    from chesszero.eval.uci import UciEngine, UciError

    script = tmp_path / "silent_uci.py"
    script.write_text(
        FAKE_UCI.replace('print("bestmove "', 'pass  # never answers: print("bestmove "'),
        encoding="utf-8",
    )
    engine = UciEngine([sys.executable, str(script)])
    engine.start()
    engine.timeout = 1.0
    with pytest.raises(UciError, match="within"):
        engine.best_move(["e2e4"], 1)
    engine.close()


def test_loop_anchor_sizes_batches_for_multi_leaf_search(tmp_path: Path) -> None:
    import dataclasses

    torch = pytest.importorskip("torch")
    from chesszero.config import Config, ModelCfg
    from chesszero.loop import anchor_generation
    from chesszero.model import build_model
    from chesszero.train.checkpoint import save_checkpoint

    script = tmp_path / "fake_uci.py"
    script.write_text(FAKE_UCI, encoding="utf-8")
    cfg = Config()
    cfg.run.device, cfg.run.logging = "cpu", "none"
    cfg.model = ModelCfg(d_model=32, n_layers=1, n_heads=2, ffn_dim=64)
    cfg.selfplay.max_plies = 40
    cfg.ladder.anchor = dataclasses.replace(
        cfg.ladder.anchor,
        engine_path=[sys.executable, str(script)],  # type: ignore[arg-type]
        games=4,
        round_games=4,
        our_nodes=16,
        leaves_per_search=8,
        engines=2,
    )
    torch.manual_seed(0)
    run = tmp_path / "run"
    save_checkpoint(run, 0, build_model(cfg.model), {"games_total": 0})
    result = anchor_generation(cfg, run, 0)
    assert result is not None and result["games"] == 4 and result["leaves_per_search"] == 8
    progress = json.loads((run / "progress.json").read_text(encoding="utf-8"))
    assert progress["anchored"][0]["generation"] == 0
