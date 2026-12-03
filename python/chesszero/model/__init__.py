"""Neural networks. All architectures share one interface (see ``base.ChessNet``)."""

from chesszero.model.base import ChessNet, NetOutput
from chesszero.model.registry import build_model

__all__ = ["ChessNet", "NetOutput", "build_model"]
