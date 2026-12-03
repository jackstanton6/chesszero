"""Phase 3: resign-threshold adjustment, false-positive counting, tree reuse via Python."""

import numpy as np
import pytest

core = pytest.importorskip("chesszero._core")

from chesszero.constants import POLICY_SIZE  # noqa: E402

pytestmark = pytest.mark.phase(3)


def test_resign_threshold_moves_towards_minus_one_only_on_evidence() -> None:
    from chesszero.loop import MIN_RESIGN_CHECKS, adjust_resign_threshold

    n = MIN_RESIGN_CHECKS
    assert adjust_resign_threshold(-0.9, n, 0, 0.05) == -0.9  # all correct
    assert adjust_resign_threshold(-0.9, n, 1, 0.05) == -0.9  # 5%: within tolerance
    assert adjust_resign_threshold(-0.9, n, 2, 0.05) == pytest.approx(-0.95)  # 10%: move
    assert adjust_resign_threshold(-0.95, n, 2, 0.05) == pytest.approx(-0.975)
    assert adjust_resign_threshold(-0.9, n - 1, n - 1, 0.05) == -0.9  # too few checks


def test_false_positives_count_only_resign_disabled_games() -> None:
    from chesszero.selfplay.driver import SelfPlayStats

    def game(would: str | None, result: str, disabled: bool = True) -> dict:
        return {
            "result": np.zeros(1, np.int8),
            "moves_uci": ["e2e4"],
            "result_str": result,
            "termination": "checkmate",
            "resign_disabled": disabled,
            "would_have_resigned": would,
        }

    s = SelfPlayStats()
    s.record(game("w", "0-1"))  # white would have resigned and did lose: correct
    s.record(game("w", "1/2-1/2"))  # white would have resigned but drew: false positive
    s.record(game("b", "1-0"))  # correct
    s.record(game("b", "0-1"))  # black won: false positive
    s.record(game(None, "1-0"))  # resignation never triggered: not a check
    s.record(game("w", "1-0", disabled=False))  # resigning game: not a check
    assert (s.resign_checks, s.resign_false_positives) == (4, 2)
    assert s.resign_false_positive_rate == 0.5


def _sims_per_search(reuse: bool) -> float:
    mgr = core.SelfPlayManager(
        3, concurrent_games=8, sims_full=32, sims_fast=8, max_plies=60, tree_reuse=reuse
    )
    games: list[dict] = []
    while len(games) < 24:
        n = len(mgr.prepare_batch()[0])
        mgr.apply_batch(np.zeros((n, POLICY_SIZE), np.float32), np.zeros((n, 3), np.float32))
        games.extend(mgr.drain_finished())
    return sum(g["fresh_sims"] for g in games) / sum(g["searches"] for g in games)


def test_tree_reuse_through_python_saves_simulations() -> None:
    without, with_reuse = _sims_per_search(False), _sims_per_search(True)
    assert without == pytest.approx(14.0, abs=1.5)  # 0.25 * 32 + 0.75 * 8
    assert with_reuse < 0.9 * without


def test_gating_stops_early_only_when_clear() -> None:
    from chesszero.config import GatingCfg
    from chesszero.eval.gating import decide_early

    gate = GatingCfg(mode="gate", threshold=0.55)
    assert decide_early(gate, 80, 0, 20) is True  # 80% after 100: clearly above 55%
    assert decide_early(gate, 20, 10, 70) is False  # 25%: clearly below
    assert decide_early(gate, 30, 40, 30) is None  # 50%: not clear, play on
    assert decide_early(gate, 0, 0, 0) is None
    latest = GatingCfg(mode="latest", regression_floor=0.45)
    assert decide_early(latest, 60, 10, 30) is True


def _cfg(tmp_games: int):  # noqa: ANN202
    from chesszero.config import Config

    cfg = Config()
    cfg.run.device = "cpu"
    cfg.selfplay.concurrent_games = 8
    cfg.selfplay.sims_full = 8
    cfg.selfplay.sims_fast = 4
    cfg.selfplay.max_plies = 40
    cfg.selfplay.games_per_generation = tmp_games
    return cfg


def _model():  # noqa: ANN202
    torch = pytest.importorskip("torch")
    from chesszero.config import ModelCfg
    from chesszero.model import build_model

    torch.manual_seed(0)
    return build_model(ModelCfg(d_model=32, n_layers=1, n_heads=2, ffn_dim=64, value_hidden=16))


def test_session_carries_games_in_progress_across_generations(tmp_path) -> None:  # noqa: ANN001
    from chesszero.selfplay.driver import count_written_games, run_selfplay_generation

    model = _model()
    s0 = run_selfplay_generation(_cfg(5), 0, model, tmp_path)
    session = s0.session
    assert count_written_games(tmp_path / "gen_00000")[0] == 5
    # Same session next generation: managers reused (games in progress continue), extra
    # finished games from generation 0 are written first, and nothing breaks.
    carried = len(session.carry)
    s1 = run_selfplay_generation(_cfg(5), 1, model, tmp_path, session=session)
    assert s1.session is session
    assert count_written_games(tmp_path / "gen_00001")[0] == 5
    assert s1.games == 5 and carried >= 0
    # A changed setting (simulations) builds a new session.
    cfg = _cfg(5)
    cfg.selfplay.sims_full = 16
    assert not session.compatible(cfg)


def test_match_rounds_stop_early_when_decided(tmp_path) -> None:  # noqa: ANN001
    from chesszero.eval.match import play_match

    a, b = _model(), _model()
    r = play_match(
        a,
        b,
        games=16,
        sims=8,
        seed=1,
        max_plies=40,
        concurrency=8,
        round_games=4,
        decide=lambda w, d, l: True,  # noqa: E741
    )
    assert r.rounds == 1 and r.games == 4 and r.decided_early is True
    r = play_match(
        a,
        b,
        games=16,
        sims=8,
        seed=1,
        max_plies=40,
        concurrency=8,
        round_games=4,
        decide=lambda w, d, l: None,  # noqa: E741
        pgn_path=tmp_path / "m.pgn",
    )
    assert r.rounds == 4 and r.games == 16 and r.decided_early is None
    text = (tmp_path / "m.pgn").read_text()
    rounds = sorted(int(x) for x in __import__("re").findall(r'\[Round "(\d+)"\]', text))
    assert rounds == list(range(1, 17)), "game numbers unique across rounds"


def test_inference_net_load_weights_updates_in_place() -> None:
    torch = pytest.importorskip("torch")
    from chesszero.inference import InferenceNet

    m1, m2 = _model(), _model()
    with torch.no_grad():
        for p in m2.parameters():
            p.add_(0.1 * torch.randn_like(p))
    mgr = core.SelfPlayManager(0, concurrent_games=3, sims_full=8, sims_fast=4)
    pieces, meta = mgr.prepare_batch()
    net = InferenceNet(m1, "cpu")
    before = net.evaluate(pieces, meta)[1]
    net.load_weights(m2)
    after = net.evaluate(pieces, meta)[1]
    expected = InferenceNet(m2, "cpu").evaluate(pieces, meta)[1]
    np.testing.assert_allclose(after, expected, atol=1e-6)
    assert not np.allclose(before, after)
