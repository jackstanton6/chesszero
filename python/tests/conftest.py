"""Phase-gated tests.

Tests marked ``@pytest.mark.phase(n)`` describe behaviour that the Phase-n work must
deliver. They are skipped until you raise ``CHESSZERO_PHASE``::

    CHESSZERO_PHASE=1 pytest      # bash
    $env:CHESSZERO_PHASE=1; pytest   # PowerShell

A phase is done when ``CHESSZERO_PHASE=<n> pytest`` and
``cargo test -- --include-ignored phase<n>`` both pass (see docs/PLAN.md).
"""

from __future__ import annotations

import os

import pytest


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    current = int(os.environ.get("CHESSZERO_PHASE", "0"))
    for item in items:
        marker = item.get_closest_marker("phase")
        if marker and marker.args[0] > current:
            item.add_marker(
                pytest.mark.skip(reason=f"needs phase {marker.args[0]} (CHESSZERO_PHASE={current})")
            )
