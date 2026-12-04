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

ARCH_VERSION = 2
"""Version of the network layout written to checkpoint ``config.json`` (Python only;
the Rust core never sees weights). Bump it when a change makes older checkpoints load
wrongly or not at all: renamed or re-ordered parameters, or new layers whose ``ModelCfg``
switch defaults to on. Version 2 = Phase 4 (RMSNorm/QK-norm/SwiGLU/relative bias/input
MLP, ``policy_head.*``, value-head SiLU); checkpoints without the key are version 1."""
