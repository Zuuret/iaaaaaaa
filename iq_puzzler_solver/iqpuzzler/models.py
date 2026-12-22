%%writefile iq_puzzler/models.py
"""Couche 1 — Modélisation géométrique unifiée pour les 3 modes d'IQ Puzzler Pro."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

Coord2D = Tuple[int, int]
Coord3D = Tuple[int, int, int]
ExtCoord = Tuple[int, ...]
FixedPiecesInput = Dict[str, Sequence[ExtCoord]]
SolutionDict = Dict[str, Tuple[ExtCoord, ...]]

ALL_55_MASK: int = (1 << 55) - 1
ALL_12_PIECES_MASK: int = (1 << 12) - 1

PIECE_IDS: Tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L")
PIECE_TO_INDEX: Dict[str, int] = {pid: idx for idx, pid in enumerate(PIECE_IDS)}

# Coordonnées canoniques 2D (r, c) des 12 pièces d'IQ Puzzler Pro (55 sphères au total)
PIECES_CANONICAL: Dict[str, Tuple[Coord2D, ...]] = {
    "A": ((0, 0), (1, 0), (1, 1)),                            # V-tromino (3)
    "B": ((0, 0), (0, 1), (0, 2), (1, 0)),                    # L-tétromino (4)
    "C": ((0, 0), (0, 1), (0, 2), (1, 1)),                    # T-tétromino (4)
    "D": ((0, 0), (0, 1), (1, 1), (1, 2)),                    # S-tétromino (4)
    "E": ((0, 0), (0, 1), (0, 2), (0, 3), (1, 0)),            # L-pentomino (5) - asymétrique
    "F": ((0, 0), (0, 1), (1, 1), (1, 2), (1, 3)),            # N-pentomino (5) - asymétrique
    "G": ((0, 0), (0, 1), (0, 2), (0, 3), (1, 2)),            # Y-pentomino (5) - asymétrique
    "H": ((0, 1), (1, 0), (1, 1), (2, 1), (2, 2)),            # F-pentomino (5) - asymétrique
    "I": ((0, 0), (0, 2), (1, 0), (1, 1), (1, 2)),            # U-pentomino (5)
    "J": ((0, 0), (1, 0), (2, 0), (2, 1), (2, 2)),            # V-pentomino (5)
    "K": ((0, 0), (0, 1), (1, 0), (1, 1), (1, 2)),            # P-pentomino (5) - asymétrique
    "L": ((0, 0), (1, 0), (1, 1), (2, 1), (2, 2)),            # W-pentomino (5)
}

PIECE_SIZES: Tuple[int, ...] = tuple(len(PIECES_CANONICAL[pid]) for pid in PIECE_IDS)

# Masques par taille de pièce pour les quotas rapides de cavités (c3, c4, c5)
MASK_SIZE_3: int = sum(1 << i for i, sz in enumerate(PIECE_SIZES) if sz == 3)  # 0x001
MASK_SIZE_4: int = sum(1 << i for i, sz in enumerate(PIECE_SIZES) if sz == 4)  # 0x00E
MASK_SIZE_5: int = sum(1 << i for i, sz in enumerate(PIECE_SIZES) if sz == 5)  # 0xFF0

# Cascade de pièces asymétriques pour le cassage de symétrie exact (E -> H -> F -> G)
SYMMETRY_CASCADE_PIECES: Tuple[int, ...] = (
    PIECE_TO_INDEX["E"],
    PIECE_TO_INDEX["H"],
    PIECE_TO_INDEX["F"],
    PIECE_TO_INDEX["G"],
)

# Masque exact 9x9 en coordonnées redressées (u, v) du mode 2D Diagonal (55 cellules)
DIAG_UV_RANGES: Dict[int, Tuple[int, int]] = {
    0: (4, 7),  # 4
    1: (4, 8),  # 5
    2: (2, 8),  # 7
    3: (2, 8),  # 7
    4: (0, 8),  # 9
    5: (0, 6),  # 7
    6: (0, 6),  # 7
    7: (0, 4),  # 5
    8: (1, 4),  # 4
}

# Les 3 familles de plans carrés dans le réseau FCC (mode 3D Pyramide)
PLANE_BASES_3D: Tuple[Tuple[Coord3D, Coord3D], ...] = (
    ((2, 0, 0), (0, 2, 0)),     # Plans horizontaux Z = const
    ((1, 1, 1), (1, 1, -1)),    # Plans diagonaux X - Y = const
    ((1, -1, 1), (1, -1, -1)),  # Plans diagonaux X + Y = const
)

# Voisinage FCC à 12 voisins (distance euclidienne pondérée = 2)
FCC_DELTAS_3D: Tuple[Coord3D, ...] = (
    (2, 0, 0), (-2, 0, 0), (0, 2, 0), (0, -2, 0),
    (1, 1, 1), (1, -1, 1), (-1, 1, 1), (-1, -1, 1),
    (1, 1, -1), (1, -1, -1), (-1, 1, -1), (-1, -1, -1),
)


class GameMode(str, Enum):
    STD_2D = "2D_STD"
    DIAG_2D = "2D_DIAG"
    PYR_3D = "3D_PYR"


BOARD_SYMMETRY_ORDER: Dict[GameMode, int] = {
    GameMode.STD_2D: 4,
    GameMode.DIAG_2D: 4,
    GameMode.PYR_3D: 8,
}


class SolveStatus(str, Enum):
    SOLVED = "SOLVED"
    UNSOLVABLE = "UNSOLVABLE"
    INVALID_INPUT = "INVALID_INPUT"
    TIMEOUT = "TIMEOUT"


@dataclass(frozen=True)
class SolveOptions:
    find_all: bool = False
    max_solutions: int = 1
    timeout_ms: Optional[float] = None
    break_symmetry: bool = True

    def effective_max_solutions(self) -> Optional[int]:
        if not self.find_all:
            return 1
        return self.max_solutions if self.max_solutions > 0 else None


@dataclass
class SolveMetrics:
    elapsed_ms: float = 0.0
    nodes_visited: int = 0
    backtracks: int = 0
    solutions_found: int = 0


@dataclass
class SolveResult:
    status: SolveStatus
    solutions: List[SolutionDict] = field(default_factory=list)
    metrics: SolveMetrics = field(default_factory=SolveMetrics)
    error_message: Optional[str] = None


def _build_reachable_sizes_table() -> Tuple[int, ...]:
    """Précalcule reachable[R_mask] : bit k = 1 ssi k est somme de tailles d'un sous-ensemble de R."""
    table = [0] * (1 << 12)
    table[0] = 1  # taille 0 réalisable avec 0 pièce
    for r_mask in range(1, 1 << 12):
        lsb = r_mask & -r_mask
        p_idx = lsb.bit_length() - 1
        prev = r_mask ^ lsb
        table[r_mask] = table[prev] | (table[prev] << PIECE_SIZES[p_idx])
    return tuple(table)


REACHABLE_SIZES: Tuple[int, ...] = _build_reachable_sizes_table()


def generate_orientations_2d(coords: Sequence[Coord2D]) -> Tuple[Tuple[Coord2D, ...], ...]:
    """Génère les orientations uniques d'une pièce 2D sous le groupe diédral D4."""
    unique = set()
    pts = list(coords)
    for _flip in range(2):
        for _rot in range(4):
            min_r = min(r for r, _ in pts)
            min_c = min(c for _, c in pts)
            norm = tuple(sorted((r - min_r, c - min_c) for r, c in pts))
            unique.add(norm)
            pts = [(c, -r) for r, c in pts]  # rotation 90°
        pts = [(r, -c) for r, c in pts]      # réflexion axiale
    return tuple(sorted(unique))


def generate_orientations_3d(coords: Sequence[Coord2D]) -> Tuple[Tuple[Coord3D, ...], ...]:
    """Plonge les orientations D4 d'une pièce plane dans les 3 familles de plans FCC."""
    orients_2d = generate_orientations_2d(coords)
    unique = set()
    for e1, e2 in PLANE_BASES_3D:
        for orient in orients_2d:
            pts3d = [
                (r * e1[0] + c * e2[0], r * e1[1] + c * e2[1], r * e1[2] + c * e2[2])
                for r, c in orient
            ]
            pts3d.sort()
            ax, ay, az = pts3d[0]  # ancre lexicographique minimale -> (0, 0, 0)
            norm = tuple((x - ax, y - ay, z - az) for x, y, z in pts3d)
            unique.add(norm)
    return tuple(sorted(unique))


def apply_sym_mask(mask: int, perm: Tuple[int, ...]) -> int:
    """Applique une permutation de cellules `perm` à un bitmask 55 bits."""
    res = 0
    tmp = mask
    while tmp:
        lsb = tmp & -tmp
        c = lsb.bit_length() - 1
        res |= 1 << perm[c]
        tmp ^= lsb
    return res


def diag_xy_to_uv(x: int, y: int) -> Coord2D:
    """Convertit des coordonnées visuelles (x, y) du mode diagonal en (u, v) ∈ [0..8]²."""
    return (x + y - 3) // 2, (y - x + 11) // 2


def diag_uv_to_xy(u: int, v: int) -> Coord2D:
    """Convertit des coordonnées redressées (u, v) du mode diagonal en visuelles (x, y)."""
    return u - v + 7, u + v - 4


def pyr_zij_to_fcc(z: int, i: int, j: int) -> Coord3D:
    """Projette une coordonnée livret (z, i, j) vers les coordonnées entières FCC (X, Y, Z)."""
    return 2 * i + z, 2 * j + z, z


def check_cavities(
    occupied: int,
    rem_pieces: int,
    neighbors_mask: Tuple[int, ...],
) -> bool:
    """Élagage par composantes connexes bitwise + table DP `REACHABLE_SIZES` + quotas c3/c4/c5."""
    if rem_pieces.bit_count() <= 1:
        return True

    empty = ALL_55_MASK ^ occupied
    reach = REACHABLE_SIZES[rem_pieces]
    c3 = 0
    c4 = 0
    c5 = 0

    while empty:
        frontier = empty & -empty
        comp = 0
        while frontier:
            comp |= frontier
            next_f = 0
            tmp = frontier
            while tmp:
                lsb = tmp & -tmp
                next_f |= neighbors_mask[lsb.bit_length() - 1]
                tmp ^= lsb
            frontier = next_f & empty & ~comp

        k = comp.bit_count()
        if not ((reach >> k) & 1):
            return False
        if k == 3:
            c3 += 1
        elif k == 4:
            c4 += 1
        elif k == 5:
            c5 += 1

        empty ^= comp

    if c3 > (rem_pieces & MASK_SIZE_3).bit_count():
        return False
    if c4 > (rem_pieces & MASK_SIZE_4).bit_count():
        return False
    if c5 > (rem_pieces & MASK_SIZE_5).bit_count():
        return False
    return True


class BoardModel:
    """Noyau géométrique immuable précalculé pour un mode de jeu donné."""

    def __init__(self, mode: GameMode) -> None:
        self.mode: GameMode = mode

        # 1. Construction des 55 cellules et bijections repères externes <-> internes
        self.cell_to_ext: Tuple[ExtCoord, ...]
        self.ext_to_cell: Dict[ExtCoord, int]
        self._internal_coords: Tuple[Tuple[int, ...], ...]
        self._internal_to_cell: Dict[Tuple[int, ...], int]
        self._init_cells()

        # 2. Graphe de voisinage (4-connexe en 2D, 12-connexe FCC en 3D)
        self.neighbors_mask: Tuple[int, ...] = self._init_neighbors()

        # 3. Symétries exactes du plateau (4 en 2D, 8 en 3D)
        self.symmetries: Tuple[Tuple[int, ...], ...] = self._init_symmetries()

        # 4. Orientations et placements légaux A_m(p)
        self.orientations_by_piece: Tuple[Tuple[Tuple[Tuple[int, ...], ...], ...], ...]
        self.placement_pieces: Tuple[int, ...]
        self.placement_piece_bits: Tuple[int, ...]
        self.placement_masks: Tuple[int, ...]
        self.placements_by_piece: Tuple[Tuple[int, ...], ...]
        self.cell_placements: Tuple[Tuple[int, ...], ...]
        self.lookup_placement: Dict[Tuple[int, int], int]
        self._init_placements()

        # 5. Filtrage de symétrie exact sur la pièce asymétrique E + stabilisateurs résiduels (3D)
        self.sym_allowed_placements: Tuple[bool, ...]
        self.cell_placements_sym: Tuple[Tuple[int, ...], ...]
        self.e_mask_stabilizers: Dict[int, Tuple[Tuple[int, ...], ...]]
        self._init_symmetry_breaking()

    # ------------------------------------------------------------------
    # Initialisation géométrique
    # ------------------------------------------------------------------
    def _init_cells(self) -> None:
        ext_list: List[ExtCoord] = []
        int_list: List[Tuple[int, ...]] = []

        if self.mode == GameMode.STD_2D:
            for r in range(5):
                for c in range(11):
                    ext_list.append((r, c))
                    int_list.append((r, c))
        elif self.mode == GameMode.DIAG_2D:
            for u, (v_min, v_max) in DIAG_UV_RANGES.items():
                for v in range(v_min, v_max + 1):
                    ext_list.append(diag_uv_to_xy(u, v))
                    int_list.append((u, v))
        elif self.mode == GameMode.PYR_3D:
            for z in range(5):
                side = 5 - z
                for i in range(side):
                    for j in range(side):
                        ext_list.append((z, i, j))
                        int_list.append(pyr_zij_to_fcc(z, i, j))
        else:
            raise ValueError(f"Mode inconnu : {self.mode}")

        assert len(ext_list) == 55, f"Attendu 55 cellules, obtenu {len(ext_list)}"
        self.cell_to_ext = tuple(ext_list)
        self.ext_to_cell = {coord: idx for idx, coord in enumerate(ext_list)}
        self._internal_coords = tuple(int_list)
        self._internal_to_cell = {coord: idx for idx, coord in enumerate(int_list)}

    def _init_neighbors(self) -> Tuple[int, ...]:
        masks: List[int] = []
        if self.mode in (GameMode.STD_2D, GameMode.DIAG_2D):
            deltas = ((-1, 0), (1, 0), (0, -1), (0, 1))
            for u, v in self._internal_coords:
                m = 0
                for du, dv in deltas:
                    nb = self._internal_to_cell.get((u + du, v + dv))
                    if nb is not None:
                        m |= 1 << nb
                masks.append(m)
        else:
            for x, y, z in self._internal_coords:
                m = 0
                for dx, dy, dz in FCC_DELTAS_3D:
                    nb = self._internal_to_cell.get((x + dx, y + dy, z + dz))
                    if nb is not None:
                        m |= 1 << nb
                masks.append(m)
        return tuple(masks)

    def _init_symmetries(self) -> Tuple[Tuple[int, ...], ...]:
        perms: List[Tuple[int, ...]] = []
        if self.mode == GameMode.STD_2D:
            transforms = [
                lambda r, c: (r, c),
                lambda r, c: (4 - r, c),
                lambda r, c: (r, 10 - c),
                lambda r, c: (4 - r, 10 - c),
            ]
            for fn in transforms:
                perms.append(tuple(self._internal_to_cell[fn(r, c)] for r, c in self._internal_coords))
        elif self.mode == GameMode.DIAG_2D:
            transforms = [
                lambda u, v: (u, v),
                lambda u, v: (v, u),
                lambda u, v: (8 - v, 8 - u),
                lambda u, v: (8 - u, 8 - v),
            ]
            for fn in transforms:
                perms.append(tuple(self._internal_to_cell[fn(u, v)] for u, v in self._internal_coords))
        else:
            # Groupe D4 sur la pyramide centrée en (X=4, Y=4)
            transforms_3d = [
                lambda dx, dy: (dx, dy),
                lambda dx, dy: (-dy, dx),
                lambda dx, dy: (-dx, -dy),
                lambda dx, dy: (dy, -dx),
                lambda dx, dy: (dy, dx),
                lambda dx, dy: (-dx, dy),
                lambda dx, dy: (-dy, -dx),
                lambda dx, dy: (dx, -dy),
            ]
            for fn in transforms_3d:
                perm = []
                for x, y, z in self._internal_coords:
                    nx, ny = fn(x - 4, y - 4)
                    perm.append(self._internal_to_cell[(nx + 4, ny + 4, z)])
                perms.append(tuple(perm))
        return tuple(perms)

    def _init_placements(self) -> None:
        all_orients: List[Tuple[Tuple[Tuple[int, ...], ...], ...]] = []
        p_pieces: List[int] = []
        p_bits: List[int] = []
        p_masks: List[int] = []
        by_piece: List[List[int]] = [[] for _ in range(12)]
        by_cell: List[List[int]] = [[] for _ in range(55)]
        lookup: Dict[Tuple[int, int], int] = {}

        is_3d = self.mode == GameMode.PYR_3D
        for p_idx, pid in enumerate(PIECE_IDS):
            canon = PIECES_CANONICAL[pid]
            orients = generate_orientations_3d(canon) if is_3d else generate_orientations_2d(canon)
            all_orients.append(orients)

            seen_masks_for_piece = set()
            for orient in orients:
                if is_3d:
                    for x0, y0, z0 in self._internal_coords:
                        mask = 0
                        valid = True
                        for dx, dy, dz in orient:
                            c = self._internal_to_cell.get((x0 + dx, y0 + dy, z0 + dz))
                            if c is None:
                                valid = False
                                break
                            mask |= 1 << c
                        if valid and mask not in seen_masks_for_piece:
                            seen_masks_for_piece.add(mask)
                else:
                    # En 2D, orient a son min à (0, 0) mais (0, 0) n'est pas forcément occupé
                    # (ex. H ou I) : on teste donc toutes les translations sur la boîte englobante
                    max_r = max(r for r, _ in orient)
                    max_c = max(c for _, c in orient)
                    rows = 5 if self.mode == GameMode.STD_2D else 9
                    cols = 11 if self.mode == GameMode.STD_2D else 9
                    for r0 in range(rows - max_r):
                        for c0 in range(cols - max_c):
                            mask = 0
                            valid = True
                            for dr, dc in orient:
                                cell = self._internal_to_cell.get((r0 + dr, c0 + dc))
                                if cell is None:
                                    valid = False
                                    break
                                mask |= 1 << cell
                            if valid and mask not in seen_masks_for_piece:
                                seen_masks_for_piece.add(mask)

            for mask in sorted(seen_masks_for_piece):
                pl_id = len(p_masks)
                p_pieces.append(p_idx)
                p_bits.append(1 << p_idx)
                p_masks.append(mask)
                by_piece[p_idx].append(pl_id)
                lookup[(p_idx, mask)] = pl_id

                tmp = mask
                while tmp:
                    lsb = tmp & -tmp
                    by_cell[lsb.bit_length() - 1].append(pl_id)
                    tmp ^= lsb

        self.orientations_by_piece = tuple(all_orients)
        self.placement_pieces = tuple(p_pieces)
        self.placement_piece_bits = tuple(p_bits)
        self.placement_masks = tuple(p_masks)
        self.placements_by_piece = tuple(tuple(lst) for lst in by_piece)
        self.cell_placements = tuple(tuple(lst) for lst in by_cell)
        self.lookup_placement = lookup

    def _init_symmetry_breaking(self) -> None:
        """Filtre les placements de la pièce E aux représentants canoniques d'orbites sous G_m."""
        e_idx = SYMMETRY_CASCADE_PIECES[0]
        allowed = [True] * len(self.placement_masks)
        e_stabs: Dict[int, Tuple[Tuple[int, ...], ...]] = {}

        for pl_id in self.placements_by_piece[e_idx]:
            mask = self.placement_masks[pl_id]
            min_img = min(apply_sym_mask(mask, perm) for perm in self.symmetries)
            if mask == min_img:
                stab = tuple(perm for perm in self.symmetries if apply_sym_mask(mask, perm) == mask)
                e_stabs[mask] = stab
            else:
                allowed[pl_id] = False

        self.sym_allowed_placements = tuple(allowed)
        self.cell_placements_sym = tuple(
            tuple(pl_id for pl_id in lst if allowed[pl_id])
            for lst in self.cell_placements
        )
        self.e_mask_stabilizers = e_stabs

    # ------------------------------------------------------------------
    # Validation, symétrie résiduelle & formatage des solutions
    # ------------------------------------------------------------------
    def validate_fixed_pieces(
        self, fixed_pieces: Optional[FixedPiecesInput]
    ) -> Tuple[Optional[List[int]], Optional[str]]:
        """Valide P_fix et retourne la liste des placement_ids correspondants ou un message d'erreur."""
        if not fixed_pieces:
            return [], None

        used_pieces = set()
        occupied = 0
        fixed_ids: List[int] = []

        for pid, coords in fixed_pieces.items():
            if pid not in PIECE_TO_INDEX:
                return None, f"Identifiant de pièce inconnu : {pid!r}"
            p_idx = PIECE_TO_INDEX[pid]
            if p_idx in used_pieces:
                return None, f"Pièce dupliquée dans P_fix : {pid!r}"
            used_pieces.add(p_idx)

            mask = 0
            seen_cells = set()
            for coord in coords:
                c_tuple = tuple(coord)
                cell = self.ext_to_cell.get(c_tuple)
                if cell is None:
                    return None, f"Coordonnée hors plateau pour la pièce {pid} : {c_tuple}"
                if cell in seen_cells:
                    return None, f"Cellule dupliquée dans la pièce {pid} : {c_tuple}"
                seen_cells.add(cell)
                mask |= 1 << cell

            pl_id = self.lookup_placement.get((p_idx, mask))
            if pl_id is None:
                return None, f"Géométrie ou orientation illégale pour la pièce {pid}"
            if occupied & mask:
                return None, f"Chevauchement détecté lors du placement de la pièce {pid}"

            occupied |= mask
            fixed_ids.append(pl_id)

        return fixed_ids, None

    def is_canonical_solution_masks(self, piece_masks: Sequence[int]) -> bool:
        """Vérifie le cassage de symétrie résiduel (cascade E -> H -> F -> G en 3D)."""
        e_mask = piece_masks[SYMMETRY_CASCADE_PIECES[0]]
        stab = self.e_mask_stabilizers.get(e_mask)
        if stab is None:
            return False
        if len(stab) == 1:
            return True  # Cas standard (100% en 2D, >85% en 3D)

        # Stabilisateur résiduel d'ordre 2 (plan miroir en 3D) : cascade H -> F -> G
        for p_idx in SYMMETRY_CASCADE_PIECES[1:]:
            m = piece_masks[p_idx]
            images = [apply_sym_mask(m, perm) for perm in stab]
            min_img = min(images)
            if m != min_img:
                return False
            stab = tuple(perm for perm, img in zip(stab, images) if img == m)
            if len(stab) == 1:
                return True
        return True

    def decode_solution(self, placement_ids: Iterable[int]) -> SolutionDict:
        """Reconstruit une solution dans le repère externe du livret."""
        sol: SolutionDict = {}
        for pl_id in placement_ids:
            pid = PIECE_IDS[self.placement_pieces[pl_id]]
            mask = self.placement_masks[pl_id]
            coords: List[ExtCoord] = []
            tmp = mask
            while tmp:
                lsb = tmp & -tmp
                coords.append(self.cell_to_ext[lsb.bit_length() - 1])
                tmp ^= lsb
            sol[pid] = tuple(sorted(coords))
        return sol

    def format_solution(self, solution: SolutionDict) -> str:
        """Produit une représentation texte lisible dans le repère visuel du mode."""
        cell_owner: Dict[ExtCoord, str] = {}
        for pid, coords in solution.items():
            for c in coords:
                cell_owner[c] = pid

        if self.mode == GameMode.STD_2D:
            lines = [
                " ".join(cell_owner.get((r, c), ".") for c in range(11))
                for r in range(5)
            ]
            return "\n".join(lines)

        if self.mode == GameMode.DIAG_2D:
            lines = []
            for y in range(9):
                row = []
                for x in range(15):
                    if (x, y) in self.ext_to_cell:
                        row.append(cell_owner.get((x, y), "."))
                    else:
                        row.append(" ")
                lines.append("".join(row).rstrip())
            return "\n".join(lines)

        # Mode 3D Pyramide : affichage couche par couche z = 0..4
        blocks = []
        for z in range(5):
            side = 5 - z
            layer_lines = [f"Couche z={z} ({side}x{side}):"]
            for i in range(side):
                layer_lines.append("  " + " ".join(cell_owner.get((z, i, j), ".") for j in range(side)))
            blocks.append("\n".join(layer_lines))
        return "\n".join(blocks)
