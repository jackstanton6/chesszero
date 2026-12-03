"""ChessZero: a chess AI that learns only from self-play.

Package map (details in docs/ARCHITECTURE.md):

- ``chesszero._core``: the Rust engine (move generation, encoding, MCTS, self-play),
  built by maturin from ``crates/cz-py``. Not imported here, so pure-Python tools
  (config checks, docs) work before the extension is built.
- ``chesszero.config``: typed, YAML-driven experiment configuration.
- ``chesszero.model``: the networks (transformer, ResNet fallback) behind one interface.
- ``chesszero.selfplay``: the self-play driver (design A: Python runs the GPU, Rust the games).
- ``chesszero.train``: replay buffer, loss, training loop, checkpoints.
- ``chesszero.eval``: gating matches, the Elo ladder, WDL -> centipawn conversion.
- ``chesszero.export``: safetensors / ONNX export and the Hugging Face model card.
- ``chesszero.data``: the on-disk training-data format.
"""

from chesszero.constants import ENCODING_VERSION, NUM_PLANES, POLICY_MAP_VERSION, POLICY_SIZE

__version__ = "0.1.0"
__all__ = ["ENCODING_VERSION", "NUM_PLANES", "POLICY_MAP_VERSION", "POLICY_SIZE", "__version__"]
