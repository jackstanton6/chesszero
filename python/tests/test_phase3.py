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
