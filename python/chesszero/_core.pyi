"""Type hints for the Rust extension module (crates/cz-py/src/lib.rs). Keep in sync."""

from typing import Any

import numpy as np
import numpy.typing as npt

__version__: str
NUM_PLANES: int
POLICY_SIZE: int
ENCODING_VERSION: int
POLICY_MAP_VERSION: int

def legal_moves(fen: str) -> list[str]: ...
def perft(fen: str, depth: int) -> int: ...
def encode_fen(fen: str) -> npt.NDArray[np.float32]:
    """Input planes of shape (22, 8, 8), side-to-move view (ARCHITECTURE section 6)."""

def policy_table() -> npt.NDArray[np.int64]:
    """(1858, 3) int64 rows of (from, to, promo); promo -1 = none/queen, 0 N, 1 B, 2 R."""

def encode_fen_compact(fen: str) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint8]]:
    """Compact training-chunk form: pieces (12,) uint64 and meta (4,) uint8."""

def fen_after(fen: str, uci: str) -> str: ...
def game_outcome(fen: str, moves: list[str] | None = None) -> str | None:
    """None, or "checkmate" / "stalemate" / "insufficient_material" / "fifty_move_rule"."""

def q_to_centipawns(q: float) -> int: ...

class SelfPlayManager:
    def __init__(self, seed: int, **settings: float | int | bool) -> None:
        """Any field of cz_selfplay::SelfPlayConfig (concurrent_games, sims_full,
        sims_fast, p_full, temperature, temperature_end, temperature_plies,
        temperature_q_cutoff, random_opening_plies, random_opening_min_plies,
        paired_openings, max_games, target_batch, max_plies, tree_reuse,
        policy_softmax_temp, resign_enabled, resign_threshold, resign_disabled_fraction)
        or cz_mcts::SearchConfig (cpuct_init, cpuct_base, fpu_reduction,
        root_fpu_reduction, dynamic_fpu, dirichlet_alpha, dirichlet_epsilon,
        dynamic_dirichlet_alpha, forced_playout_k, policy_target_pruning,
        max_leaves_per_tree). Unknown names raise ValueError; sims_full and sims_fast
        must be >= 2."""
    @property
    def num_slots(self) -> int: ...
    @property
    def active_games(self) -> int: ...
    def prepare_batch(self) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint8]]:
        """Compact batch (pieces (n, 12), meta (n, 4)): one leaf per active game (more
        with target_batch). n == 0 once a max_games manager has finished every game.
        Runs on all cores with the GIL released."""
    def set_resign(self, enabled: bool, threshold: float) -> None:
        """Change resignation settings between generations (from the next move on);
        resets every live game's low-value streak."""
    def batch_roots(self) -> list[tuple[int, bool]]:
        """(game_index, white_to_move_at_root) per position of the current batch."""
    def apply_batch(
        self, policy_logits: npt.NDArray[np.float32], wdl_logits: npt.NDArray[np.float32]
    ) -> None: ...
    def drain_finished(self) -> list[dict[str, Any]]:
        """One dict per finished game: the section 13.1 sample arrays (pieces, meta,
        policy_offsets, policy_index, policy_prob, result, root_wdl, plies_left; probs and
        root_wdl as float32) plus game_index, moves_uci, moves_san, result_str,
        termination, resigned, resign_disabled, would_have_resigned,
        random_opening_plies, fresh_sims and searches (fresh_sims / searches = the
        simulations actually searched per move, reused visits excluded)."""

class PositionSearch:
    """One noise-free search per FEN, batched like SelfPlayManager (test suites, analysis)."""

    def __init__(
        self,
        fens: list[str],
        sims: int,
        policy_softmax_temp: float = 1.0,
        leaves_per_search: int = 1,
        moves: list[list[str]] | None = None,
        **search: float | int | bool,
    ) -> None:
        """``leaves_per_search``: leaves one search may add to each batch (virtual loss);
        more means fewer network calls per search. ``moves[i]`` (UCI) is played from
        ``fens[i]`` first, so the search sees the game's repetition history."""
    def prepare_batch(self) -> tuple[npt.NDArray[np.uint64], npt.NDArray[np.uint8]]:
        """Compact batch (pieces (n, 12), meta (n, 4)); n == 0 when every search is done."""
    def apply_batch(
        self, policy_logits: npt.NDArray[np.float32], wdl_logits: npt.NDArray[np.float32]
    ) -> None: ...
    def results(self) -> list[dict[str, Any]]:
        """Per FEN: best_move (UCI or None), visits {uci: n}, q (side-to-move view)."""
