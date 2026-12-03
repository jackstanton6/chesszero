"""Constants shared with the Rust core.

These duplicate values compiled into ``chesszero._core``; ``tests/test_core_contract.py``
fails if the two ever disagree. Bump the versions whenever the layouts change so old
data and checkpoints are rejected instead of silently misread.
"""

NUM_PLANES = 22
"""Input planes per position (docs/ARCHITECTURE.md, "Board encoding")."""

POLICY_SIZE = 1858
"""Policy outputs (docs/ARCHITECTURE.md, "Move encoding")."""

ENCODING_VERSION = 1
POLICY_MAP_VERSION = 1

DATA_FORMAT_VERSION = 1
"""Version of the .npz training-chunk schema (chesszero.data.format)."""
