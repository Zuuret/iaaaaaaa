"""Couche 2 — Mécanismes de résolution exacts : BitmaskSolver et DLXSolver."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

from .models import (
    ALL_12_PIECES_MASK,
    ALL_55_MASK,
    BoardModel,
    FixedPiecesInput,
    SolutionDict,
    SolveMetrics,
    SolveOptions,
    SolveResult,
    SolveStatus,
    check_cavities,
)


class BaseSolver(ABC):
    """Interface commune à tous les moteurs de résolution."""

    def __init__(self, model: BoardModel, name: str) -> None:
        self.model = model
        self.name = name

    @abstractmethod
    def solve(
        self,
        fixed_pieces: Optional[FixedPiecesInput] = None,
        options: Optional[SolveOptions] = None,
    ) -> SolveResult:
        raise NotImplementedError


# ======================================================================
# Mécanisme 1 : Backtracking + Bitmasks + MRV + Élagage de cavités O(1)
# ======================================================================
class BitmaskSolver(BaseSolver):
    """Solveur par Backtracking canonique guidé par MRV, bitmasks 64 bits et cavités."""

    def __init__(self, model: BoardModel, use_cavity_pruning: bool = True) -> None:
        name = "BT-MRV-CAV" if use_cavity_pruning else "BT-MRV"
        super().__init__(model, name=name)
        self.use_cavity_pruning = use_cavity_pruning

    def solve(
        self,
        fixed_pieces: Optional[FixedPiecesInput] = None,
        options: Optional[SolveOptions] = None,
    ) -> SolveResult:
        opts = options or SolveOptions()
        t0 = time.perf_counter()

        fixed_ids, err = self.model.validate_fixed_pieces(fixed_pieces)
        if err is not None or fixed_ids is None:
            return SolveResult(
                status=SolveStatus.INVALID_INPUT,
                metrics=SolveMetrics(elapsed_ms=(time.perf_counter() - t0) * 1000.0),
                error_message=err,
            )

        use_sym = opts.break_symmetry and len(fixed_ids) == 0
        cell_pl = self.model.cell_placements_sym if use_sym else self.model.cell_placements
        p_masks = self.model.placement_masks
        p_pieces = self.model.placement_pieces
        p_bits = self.model.placement_piece_bits
        neighbors = self.model.neighbors_mask
        use_cav = self.use_cavity_pruning

        max_sols = opts.effective_max_solutions()
        deadline = (t0 + opts.timeout_ms / 1000.0) if opts.timeout_ms is not None else None

        occupied0 = 0
        rem0 = ALL_12_PIECES_MASK
        stack: List[int] = list(fixed_ids)
        piece_masks = [0] * 12
        for pl_id in fixed_ids:
            occupied0 |= p_masks[pl_id]
            rem0 ^= p_bits[pl_id]
            piece_masks[p_pieces[pl_id]] = p_masks[pl_id]

        solutions: List[SolutionDict] = []
        nodes_visited = 0
        backtracks = 0
        timed_out = False

        def search(occupied: int, rem_pieces: int) -> None:
            nonlocal nodes_visited, backtracks, timed_out
            nodes_visited += 1

            if deadline is not None and (nodes_visited & 1023) == 0:
                if time.perf_counter() >= deadline:
                    timed_out = True
                    return

            if rem_pieces == 0:
                if not use_sym or self.model.is_canonical_solution_masks(piece_masks):
                    solutions.append(self.model.decode_solution(stack))
                return

            if use_cav and not check_cavities(occupied, rem_pieces, neighbors):
                backtracks += 1
                return

            # Sélection MRV de la cellule pivot c* (fail-first + forçage unitaire)
            best_cell = -1
            best_count = 10**9
            empty = ALL_55_MASK ^ occupied

            while empty:
                lsb = empty & -empty
                c = lsb.bit_length() - 1
                empty ^= lsb

                cnt = 0
                for pl_id in cell_pl[c]:
                    if (rem_pieces & p_bits[pl_id]) and not (occupied & p_masks[pl_id]):
                        cnt += 1
                        if cnt >= best_count:
                            break
                if cnt == 0:
                    backtracks += 1
                    return
                if cnt < best_count:
                    best_count = cnt
                    best_cell = c
                    if cnt == 1:
                        break

            # Branchement canonique sur les placements légaux couvrant best_cell
            for pl_id in cell_pl[best_cell]:
                bit = p_bits[pl_id]
                if (rem_pieces & bit) and not (occupied & p_masks[pl_id]):
                    m = p_masks[pl_id]
                    p_idx = p_pieces[pl_id]
                    stack.append(pl_id)
                    piece_masks[p_idx] = m

                    search(occupied | m, rem_pieces ^ bit)

                    stack.pop()
                    if timed_out or (max_sols is not None and len(solutions) >= max_sols):
                        return

            backtracks += 1

        search(occupied0, rem0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if timed_out and not solutions:
            status = SolveStatus.TIMEOUT
        elif solutions:
            status = SolveStatus.TIMEOUT if timed_out else SolveStatus.SOLVED
        else:
            status = SolveStatus.UNSOLVABLE

        return SolveResult(
            status=status,
            solutions=solutions,
            metrics=SolveMetrics(
                elapsed_ms=elapsed_ms,
                nodes_visited=nodes_visited,
                backtracks=backtracks,
                solutions_found=len(solutions),
            ),
        )


# ======================================================================
# Mécanisme 2 : Algorithm X avec Dancing Links (DLX) + Option Hybride CAV
# ======================================================================
class _DLXMatrix:
    """Matrice toroïdale doublement chaînée en tableaux plats (67 colonnes)."""

    NUM_COLS = 67  # 1..12 = pièces, 13..67 = cellules

    def __init__(self, model: BoardModel, break_symmetry: bool) -> None:
        self.model = model
        n_headers = self.NUM_COLS + 1  # 0 = racine H

        self.L: List[int] = [(i - 1) % n_headers for i in range(n_headers)]
        self.R: List[int] = [(i + 1) % n_headers for i in range(n_headers)]
        self.U: List[int] = list(range(n_headers))
        self.D: List[int] = list(range(n_headers))
        self.C: List[int] = list(range(n_headers))
        self.size: List[int] = [0] * n_headers
        self.row_id: List[int] = [-1] * n_headers
        self.row_first_node: Dict[int, int] = {}

        allowed = model.sym_allowed_placements if break_symmetry else None
        for pl_id, (p_idx, mask) in enumerate(zip(model.placement_pieces, model.placement_masks)):
            if allowed is not None and not allowed[pl_id]:
                continue

            cols = [p_idx + 1]
            tmp = mask
            while tmp:
                lsb = tmp & -tmp
                cols.append(lsb.bit_length() - 1 + 13)
                tmp ^= lsb

            first = len(self.L)
            m = len(cols)
            self.row_first_node[pl_id] = first

            for k, col in enumerate(cols):
                idx = first + k
                up = self.U[col]
                self.L.append(first + ((k - 1) % m))
                self.R.append(first + ((k + 1) % m))
                self.U.append(up)
                self.D.append(col)
                self.C.append(col)
                self.row_id.append(pl_id)

                self.D[up] = idx
                self.U[col] = idx
                self.size[col] += 1

    def cover(self, col: int) -> None:
        L, R, U, D, C, size = self.L, self.R, self.U, self.D, self.C, self.size
        R[L[col]] = R[col]
        L[R[col]] = L[col]
        i = D[col]
        while i != col:
            j = R[i]
            while j != i:
                U[D[j]] = U[j]
                D[U[j]] = D[j]
                size[C[j]] -= 1
                j = R[j]
            i = D[i]

    def uncover(self, col: int) -> None:
        L, R, U, D, C, size = self.L, self.R, self.U, self.D, self.C, self.size
        i = U[col]
        while i != col:
            j = L[i]
            while j != i:
                size[C[j]] += 1
                U[D[j]] = j
                D[U[j]] = j
                j = L[j]
            i = U[i]
        R[L[col]] = col
        L[R[col]] = col


class DLXSolver(BaseSolver):
    """Solveur Algorithm X (Dancing Links) avec option hybride d'élagage de cavités."""

    def __init__(self, model: BoardModel, use_cavity_pruning: bool = False) -> None:
        name = "DLX-CAV" if use_cavity_pruning else "DLX"
        super().__init__(model, name=name)
        self.use_cavity_pruning = use_cavity_pruning
        # Matrices pré-construites réutilisables (restaurées exactement par uncover)
        self._mat_full = _DLXMatrix(model, break_symmetry=False)
        self._mat_sym = _DLXMatrix(model, break_symmetry=True)

    def solve(
        self,
        fixed_pieces: Optional[FixedPiecesInput] = None,
        options: Optional[SolveOptions] = None,
    ) -> SolveResult:
        opts = options or SolveOptions()
        t0 = time.perf_counter()

        fixed_ids, err = self.model.validate_fixed_pieces(fixed_pieces)
        if err is not None or fixed_ids is None:
            return SolveResult(
                status=SolveStatus.INVALID_INPUT,
                metrics=SolveMetrics(elapsed_ms=(time.perf_counter() - t0) * 1000.0),
                error_message=err,
            )

        use_sym = opts.break_symmetry and len(fixed_ids) == 0
        mat = self._mat_sym if use_sym else self._mat_full

        L, R, U, D, C, size, row_id = mat.L, mat.R, mat.U, mat.D, mat.C, mat.size, mat.row_id
        cover = mat.cover
        uncover = mat.uncover

        p_masks = self.model.placement_masks
        p_pieces = self.model.placement_pieces
        p_bits = self.model.placement_piece_bits
        neighbors = self.model.neighbors_mask
        use_cav = self.use_cavity_pruning

        max_sols = opts.effective_max_solutions()
        deadline = (t0 + opts.timeout_ms / 1000.0) if opts.timeout_ms is not None else None

        occupied0 = 0
        rem0 = ALL_12_PIECES_MASK
        stack: List[int] = []
        piece_masks = [0] * 12
        covered_fixed_cols: List[int] = []

        solutions: List[SolutionDict] = []
        nodes_visited = 0
        backtracks = 0
        timed_out = False

        def search(occupied: int, rem_pieces: int) -> None:
            nonlocal nodes_visited, backtracks, timed_out
            nodes_visited += 1

            if deadline is not None and (nodes_visited & 1023) == 0:
                if time.perf_counter() >= deadline:
                    timed_out = True
                    return

            if R[0] == 0:
                if not use_sym or self.model.is_canonical_solution_masks(piece_masks):
                    solutions.append(self.model.decode_solution(stack))
                return

            if use_cav and not check_cavities(occupied, rem_pieces, neighbors):
                backtracks += 1
                return

            # Heuristique S : colonne active de taille minimale (12 pièces + 55 cellules)
            c_star = R[0]
            min_sz = size[c_star]
            c = R[c_star]
            while c != 0:
                sz = size[c]
                if sz < min_sz:
                    min_sz = sz
                    c_star = c
                    if sz <= 1:
                        break
                c = R[c]

            if min_sz == 0:
                backtracks += 1
                return

            cover(c_star)
            r = D[c_star]
            while r != c_star:
                pl_id = row_id[r]
                stack.append(pl_id)
                p_idx = p_pieces[pl_id]
                m = p_masks[pl_id]
                piece_masks[p_idx] = m

                j = R[r]
                while j != r:
                    cover(C[j])
                    j = R[j]

                search(occupied | m, rem_pieces ^ p_bits[pl_id])

                j = L[r]
                while j != r:
                    uncover(C[j])
                    j = L[j]

                stack.pop()
                if timed_out or (max_sols is not None and len(solutions) >= max_sols):
                    break
                r = D[r]

            uncover(c_star)
            if not (timed_out or (max_sols is not None and len(solutions) >= max_sols)):
                backtracks += 1

        try:
            # Réduction initiale de la matrice pour P_fix
            for pl_id in fixed_ids:
                first = mat.row_first_node[pl_id]
                col0 = C[first]
                cover(col0)
                covered_fixed_cols.append(col0)
                j = R[first]
                while j != first:
                    col = C[j]
                    cover(col)
                    covered_fixed_cols.append(col)
                    j = R[j]

                stack.append(pl_id)
                occupied0 |= p_masks[pl_id]
                rem0 ^= p_bits[pl_id]
                piece_masks[p_pieces[pl_id]] = p_masks[pl_id]

            search(occupied0, rem0)
        finally:
            # Restauration exacte en ordre strictement LIFO (matrice réutilisable sans coût)
            for col in reversed(covered_fixed_cols):
                uncover(col)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if timed_out and not solutions:
            status = SolveStatus.TIMEOUT
        elif solutions:
            status = SolveStatus.TIMEOUT if timed_out else SolveStatus.SOLVED
        else:
            status = SolveStatus.UNSOLVABLE

        return SolveResult(
            status=status,
            solutions=solutions,
            metrics=SolveMetrics(
                elapsed_ms=elapsed_ms,
                nodes_visited=nodes_visited,
                backtracks=backtracks,
                solutions_found=len(solutions),
            ),
        )
