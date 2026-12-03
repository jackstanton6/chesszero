"""WDL -> centipawns, matching the Rust implementation (cz-engine/src/eval.rs).

Formula (Lichess logistic model, https://lichess.org/page/accuracy)::

    Q  = W - L                                  in [-1, 1]
    cp = ln((1 + Q) / (1 - Q)) / 0.00368208     (~= 271.6 * ln(E / (1 - E)), E = (Q + 1) / 2)

Display convention only: ChessZero predicts W/D/L, not material.
"""

from __future__ import annotations

import math

K = 0.00368208
MAX_CP = 2000


def wdl_to_q(win: float, draw: float, loss: float) -> float:
    total = win + draw + loss
    return (win - loss) / total if total > 0 else 0.0


def q_to_centipawns(q: float) -> int:
    q = min(max(q, -0.999999), 0.999999)
    cp = math.log((1 + q) / (1 - q)) / K
    return max(-MAX_CP, min(MAX_CP, round(cp)))


def centipawns_to_q(cp: int) -> float:
    return 2 / (1 + math.exp(-K * cp)) - 1
