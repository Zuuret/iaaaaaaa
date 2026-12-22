"""Solveur exact pour IQ Puzzler Pro (modes 2D Standard, 2D Diagonal et 3D Pyramide)."""

from .models import (
    ALL_12_PIECES_MASK,
    ALL_55_MASK,
    BOARD_SYMMETRY_ORDER,
    PIECE_IDS,
    PIECES_CANONICAL,
    REACHABLE_SIZES,
    BoardModel,
    GameMode,
    SolveMetrics,
    SolveOptions,
    SolveResult,
    SolveStatus,
)
from .solvers import BaseSolver, BitmaskSolver, DLXSolver
from .validator import verify_solution

__all__ = [
    "ALL_12_PIECES_MASK",
    "ALL_55_MASK",
    "BOARD_SYMMETRY_ORDER",
    "PIECE_IDS",
    "PIECES_CANONICAL",
    "REACHABLE_SIZES",
    "BoardModel",
    "GameMode",
    "SolveMetrics",
    "SolveOptions",
    "SolveResult",
    "SolveStatus",
    "BaseSolver",
    "BitmaskSolver",
    "DLXSolver",
    "verify_solution",
]
