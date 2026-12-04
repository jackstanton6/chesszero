"""Phase 2.4-2.6: loss, replay buffer, checkpoints, matches and the resumable loop."""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("chesszero._core")

from chesszero.config import Config, ModelCfg, WindowCfg  # noqa: E402
from chesszero.constants import POLICY_SIZE  # noqa: E402
from chesszero.model import build_model  # noqa: E402
from chesszero.model.base import NetOutput  # noqa: E402
from chesszero.train.buffer import ReplayBuffer  # noqa: E402
from chesszero.train.checkpoint import (  # noqa: E402
    latest_generation,
    load_checkpoint,
    save_checkpoint,
)
from chesszero.train.loss import chesszero_loss  # noqa: E402

pytestmark = pytest.mark.phase(2)

SMALL = ModelCfg(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, value_hidden=16)


# ----------------------------------------------------------------------------- loss


def _loss_batch() -> dict[str, torch.Tensor]:
    legal = torch.zeros(2, POLICY_SIZE, dtype=torch.bool)
    legal[:, :4] = True
    pi = torch.zeros(2, POLICY_SIZE)
    pi[:, :4] = torch.tensor([0.7, 0.1, 0.1, 0.1])
    return {
        "policy": pi,
        "legal_mask": legal,
        "wdl": torch.tensor([[1.0, 0, 0], [0, 0, 1.0]]),
        "plies_left": torch.zeros(2),
    }


def test_loss_is_finite_and_ignores_illegal_logits() -> None:
    batch = _loss_batch()
    logits = torch.zeros(2, POLICY_SIZE)
    logits[:, 100:] = 1e4  # huge logits on illegal moves must not matter
    out = NetOutput(policy=logits, wdl=torch.zeros(2, 3))
    loss, m = chesszero_loss(out, batch)
    assert torch.isfinite(loss)
    assert m["policy_loss"] == pytest.approx(np.log(4), abs=1e-5)  # uniform over 4 legal
    assert m["value_loss"] == pytest.approx(np.log(3), abs=1e-5)
    assert m["policy_entropy"] == pytest.approx(np.log(4), abs=1e-5)


def test_policy_kl_is_zero_when_the_net_matches_the_search() -> None:
    batch = _loss_batch()
    logits = torch.full((2, POLICY_SIZE), -5.0)
    logits[:, :4] = torch.log(torch.tensor([0.7, 0.1, 0.1, 0.1]))
    _, m = chesszero_loss(NetOutput(policy=logits, wdl=torch.zeros(2, 3)), batch)
    assert m["policy_kl"] == pytest.approx(0.0, abs=1e-5)


# --------------------------------------------------------------------------- buffer


def _write_games(tmp: Path, n_chunks: int, games_per_chunk: int = 3) -> list[Path]:
    from chesszero import _core
    from chesszero.data.format import write_chunk
    from chesszero.selfplay.driver import games_to_chunk

    mgr = _core.SelfPlayManager(0, concurrent_games=4, sims_full=8, sims_fast=4, max_plies=30)
    paths = []
    games: list[dict] = []
    while len(paths) < n_chunks:
        pieces, _ = mgr.prepare_batch()
        n = len(pieces)
        mgr.apply_batch(np.zeros((n, POLICY_SIZE), np.float32), np.zeros((n, 3), np.float32))
        games.extend(mgr.drain_finished())
        while len(games) >= games_per_chunk and len(paths) < n_chunks:
            chunk, games = games_to_chunk(games[:games_per_chunk]), games[games_per_chunk:]
            path = tmp / f"chunk_{len(paths):06d}.npz"
            write_chunk(path, chunk, generation=0)
            paths.append(path)
    return paths


def test_buffer_batches_are_well_formed(tmp_path: Path) -> None:
    paths = _write_games(tmp_path, 2)
    buf = ReplayBuffer(WindowCfg(min_samples=0), np.random.default_rng(0))
    assert buf.add_chunks(paths) == len(buf) > 0
    b = buf.sample_batch(64)
    assert b["pieces"].shape == (64, 12) and b["meta"].shape == (64, 4)
    np.testing.assert_allclose(b["policy"].sum(1), 1.0, atol=1e-5)
    assert not (b["policy"] > 0)[~b["legal_mask"]].any(), "probability on an illegal move"
    assert (b["legal_mask"].sum(1) >= 1).all()
    np.testing.assert_allclose(b["wdl"].sum(1), 1.0)
    assert set(np.unique(b["wdl"])) <= {0.0, 1.0}


def test_buffer_window_evicts_oldest_chunks(tmp_path: Path) -> None:
    paths = _write_games(tmp_path, 4)
    sizes = [ReplayBuffer(WindowCfg(), np.random.default_rng(0)).add_chunks([p]) for p in paths]
    # A window that holds roughly one chunk keeps only the newest ones.
    cfg = WindowCfg(min_samples=1, max_samples=sizes[-1], c=1)
    buf = ReplayBuffer(cfg, np.random.default_rng(0))
    buf.add_chunks(paths)
    assert buf.total_samples_seen == sum(sizes)
    assert len(buf.chunks) == 1 and len(buf) == sizes[-1]


# ----------------------------------------------------------------------- checkpoint


def test_checkpoint_round_trip(tmp_path: Path) -> None:
    torch.manual_seed(1)
    model = build_model(SMALL)
    # Make the zero-initialised heads non-trivial so the comparison means something.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01 * torch.randn_like(p))
    save_checkpoint(tmp_path, 3, model, {"samples_total": 10}, {"step": 7})
    ckpt = load_checkpoint(tmp_path, 3, with_train_state=True)
    x = torch.rand(2, 22, 8, 8)
    with torch.no_grad():
        torch.testing.assert_close(ckpt.model.eval()(x).policy, model.eval()(x).policy)
    assert ckpt.meta["samples_total"] == 10 and ckpt.meta["generation"] == 3
    assert ckpt.train_state == {"step": 7}
    assert latest_generation(tmp_path) == 3


def test_checkpoint_rejects_another_encoding(tmp_path: Path) -> None:
    d = save_checkpoint(tmp_path, 0, build_model(SMALL), {})
    config = json.loads((d / "config.json").read_text())
    config["encoding_version"] = 999
    (d / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="encoding_version"):
        load_checkpoint(tmp_path, 0)


# ---------------------------------------------------------------------------- match


def test_match_plays_paired_games_and_writes_pgn(tmp_path: Path) -> None:
    from chesszero.eval.match import play_match

    torch.manual_seed(0)
    a, b = build_model(SMALL), build_model(SMALL)
    pgn = tmp_path / "m.pgn"
    r = play_match(a, b, games=8, sims=8, seed=1, max_plies=40, concurrency=4, pgn_path=pgn)
    assert r.games == 8
    text = pgn.read_text()
    assert text.count("[Event ") == 8
    assert '[White "A"]' in text and '[White "B"]' in text


# ----------------------------------------------------------------------------- loop


def _loop_cfg(out_dir: Path) -> Config:
    cfg = Config()
    cfg.run.name = "t"
    cfg.run.out_dir = str(out_dir)
    cfg.run.device = "cpu"
    cfg.run.logging = "none"
    cfg.model = SMALL
    cfg.selfplay.concurrent_games = 8
    cfg.selfplay.sims_full = 8
    cfg.selfplay.sims_fast = 4
    cfg.selfplay.max_plies = 40
    cfg.selfplay.games_per_generation = 8
    cfg.train.batch_size = 32
    cfg.train.warmup_steps = 5
    cfg.train.window = WindowCfg(min_samples=100, max_samples=5000, c=500)
    cfg.gating.games = 4
    cfg.gating.sims = 8
    return cfg


def test_loop_runs_generations_and_resumes(tmp_path: Path) -> None:
    from chesszero.loop import run_loop

    cfg = _loop_cfg(tmp_path)
    state = run_loop(cfg, max_generations=1)
    assert state["generation"] == 1 and state["stage"] == "selfplay"
    run_dir = tmp_path / "t"
    meta = json.loads((run_dir / "checkpoints/gen_00001/meta.json").read_text())
    assert meta["parent"] == 0 and meta["samples_total"] > 0 and "gating" in meta
    assert (run_dir / "gating/gen_00001.pgn").exists()

    # A second call continues from state.json instead of starting over.
    state = run_loop(cfg, max_generations=2)
    assert state["generation"] == 2
    assert latest_generation(run_dir) == 2
    meta2 = json.loads((run_dir / "checkpoints/gen_00002/meta.json").read_text())
    assert meta2["train_steps_total"] > meta["train_steps_total"]
    assert meta2["samples_total"] > meta["samples_total"]


def test_loop_resumes_mid_stage_and_honours_pause(tmp_path: Path) -> None:
    from chesszero.loop import run_loop
    from chesszero.train.checkpoint import read_state, write_state

    cfg = _loop_cfg(tmp_path)
    run_dir = tmp_path / "t"
    from chesszero.loop import run_stage
    from chesszero.metrics import NullLogger

    state = run_loop(cfg, max_generations=1)
    state, _ = run_stage(cfg, run_dir, state, NullLogger())  # generation 1 self-play
    assert state["stage"] == "train"
    # Simulate a crash in the middle of generation 1's training: a half-written
    # checkpoint 2 without meta.json, state still "train". The loop must redo the stage.
    (run_dir / "checkpoints/gen_00002").mkdir(parents=True)
    (run_dir / "checkpoints/gen_00002/model.safetensors.tmp").write_bytes(b"partial")
    assert latest_generation(run_dir) == 1
    write_state(run_dir, state)
    (run_dir / "PAUSE").touch()
    assert run_loop(cfg, max_generations=2) == state, "PAUSE stops before any stage"
    assert state["stage"] == "train" and "resign_threshold" in state
    (run_dir / "PAUSE").unlink()
    state = run_loop(cfg, max_generations=2)
    assert state["generation"] == 2 and state["stage"] == "selfplay"
    assert read_state(run_dir) == state
