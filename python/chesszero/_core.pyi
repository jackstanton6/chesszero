"""Type hints for the Rust extension module (crates/cz-py/src/lib.rs). Keep in sync."""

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

def q_to_centipawns(q: float) -> int: ...

class SelfPlayManager:
    def __init__(
        self,
        seed: int,
        concurrent_games: int = 256,
        sims_full: int = 400,
        sims_fast: int = 80,
        p_full: float = 0.25,
        max_plies: int = 450,
    ) -> None: ...
    @property
    def num_slots(self) -> int: ...
    def prepare_batch(self) -> npt.NDArray[np.float32]:
        """Planes of shape (n, 22, 8, 8)."""
    def apply_batch(
        self, policy_logits: npt.NDArray[np.float32], wdl_logits: npt.NDArray[np.float32]
    ) -> None: ...
    def drain_finished(self) -> list[dict[str, object]]: ...
