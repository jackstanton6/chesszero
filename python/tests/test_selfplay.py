"""Self-play: the Rust manager through Python, and the chunk/PGN-writing driver."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
core = pytest.importorskip("chesszero._core")

from chesszero.config import Config, ModelCfg  # noqa: E402
from chesszero.constants import POLICY_SIZE  # noqa: E402
from chesszero.data.format import read_chunk  # noqa: E402
from chesszero.model import build_model  # noqa: E402

pytestmark = pytest.mark.phase(2)

FAST = {"sims_full": 8, "sims_fast": 4, "max_plies": 40}


def _play_uniform(mgr, games: int) -> list[dict]:
    done: list[dict] = []
    while len(done) < games:
        pieces, meta = mgr.prepare_batch()
        assert pieces.shape == (len(pieces), 12) and meta.shape == (len(pieces), 4)
        n = len(pieces)
        mgr.apply_batch(
            np.zeros((n, POLICY_SIZE), dtype=np.float32), np.zeros((n, 3), dtype=np.float32)
        )
        done.extend(mgr.drain_finished())
    return done


def test_manager_rejects_unknown_settings() -> None:
    with pytest.raises(ValueError, match="sims_ful"):
        core.SelfPlayManager(1, sims_ful=10)
    with pytest.raises(ValueError, match="at least 2"):
        core.SelfPlayManager(1, sims_fast=1)


def test_drained_games_have_consistent_arrays() -> None:
    mgr = core.SelfPlayManager(3, concurrent_games=4, p_full=0.5, **FAST)
    games = _play_uniform(mgr, 6)
    for g in games:
        n = len(g["result"])
        assert g["pieces"].shape == (n, 12) and g["pieces"].dtype == np.uint64
        assert g["meta"].shape == (n, 4)
        assert g["policy_offsets"].shape == (n + 1,)
        assert len(g["moves_uci"]) == len(g["moves_san"])
        assert g["result_str"] in {"1-0", "0-1", "1/2-1/2"}
        off = g["policy_offsets"]
        for i in range(n):
            assert abs(g["policy_prob"][off[i] : off[i + 1]].sum() - 1.0) < 1e-4
        # Results are from each sample's side-to-move view: both signs in a decisive game.
        if g["result_str"] != "1/2-1/2" and n >= 2:
            black_to_move = (g["meta"][:, 0] & (1 << 4)) != 0
            if black_to_move.any() and (~black_to_move).any():
                assert set(g["result"][black_to_move]) != set(g["result"][~black_to_move])


def _cfg(games: int) -> Config:
    cfg = Config()
    cfg.run.device = "cpu"
    cfg.selfplay.concurrent_games = 8
    cfg.selfplay.sims_full = 8
    cfg.selfplay.sims_fast = 4
    cfg.selfplay.max_plies = 40
    cfg.selfplay.games_per_generation = games
    return cfg


def _tiny_model() -> torch.nn.Module:
    torch.manual_seed(0)
    return build_model(ModelCfg(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, value_hidden=16))


def test_driver_writes_readable_chunks_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from chesszero.selfplay import driver

    monkeypatch.setattr(driver, "GAMES_PER_CHUNK", 4)
    model = _tiny_model()
    stats = driver.run_selfplay_generation(_cfg(6), 0, model, tmp_path)
    assert stats.games == 6
    gen_dir = tmp_path / "gen_00000"
    assert sorted(p.name for p in gen_dir.glob("chunk_*.npz")) == [
        "chunk_000000.npz",
        "chunk_000001.npz",
    ]
    assert driver.count_written_games(gen_dir) == (6, 2)
    chunk, generation = read_chunk(gen_dir / "chunk_000000.npz")
    assert generation == 0
    assert set(np.unique(chunk.game_id)) <= {0, 1, 2, 3}
    pgn = (gen_dir / "games_000000.pgn").read_text(encoding="utf-8")
    assert pgn.count("[Event ") == 4 and '[Generation "0"]' in pgn

    # Resume: asking for 10 games plays only the missing 4 and appends chunk 2.
    stats = driver.run_selfplay_generation(_cfg(10), 0, model, tmp_path)
    assert stats.games == 4
    assert driver.count_written_games(gen_dir) == (10, 3)
    # Already complete: nothing to do.
    assert driver.run_selfplay_generation(_cfg(10), 0, model, tmp_path).games == 0


def test_pgn_movetext() -> None:
    from chesszero.selfplay.driver import game_to_pgn

    game = {
        "moves_san": ["f3", "e5", "g4", "Qh4#"],
        "result_str": "0-1",
        "termination": "checkmate",
        "resign_disabled": False,
        "random_opening_plies": 0,
        "would_have_resigned": None,
    }
    pgn = game_to_pgn(game, generation=3, round_no=1, sims="8/4")
    assert "1. f3 e5 2. g4 Qh4# 0-1" in pgn
    assert '[Termination "checkmate"]' in pgn


def test_inference_net_matches_the_model() -> None:
    from chesszero.data.format import unpack_planes
    from chesszero.inference import InferenceNet

    model = _tiny_model()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    mgr = core.SelfPlayManager(0, concurrent_games=5, **FAST)
    pieces, meta = mgr.prepare_batch()
    policy, wdl = InferenceNet(model, "cpu").evaluate(pieces, meta)
    with torch.no_grad():
        ref = model.eval()(torch.from_numpy(unpack_planes(pieces, meta)))
    np.testing.assert_allclose(policy, ref.policy.numpy(), atol=1e-5)
    np.testing.assert_allclose(wdl, ref.wdl.numpy(), atol=1e-5)


def test_driver_reports_progress(tmp_path: Path) -> None:
    from chesszero.selfplay import driver

    seen = []
    driver.run_selfplay_generation(
        _cfg(4), 0, _tiny_model(), tmp_path, progress_every_s=0, on_progress=seen.append
    )
    assert seen and seen[-1].positions_evaluated > 0
