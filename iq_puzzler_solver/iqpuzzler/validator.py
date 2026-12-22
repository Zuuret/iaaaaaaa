"""Vérificateur indépendant hors moteur garantissant la validité formelle des solutions."""

from __future__ import annotations

from typing import Optional, Tuple

from .models import ALL_55_MASK, PIECE_IDS, PIECE_TO_INDEX, BoardModel, FixedPiecesInput, SolutionDict


def verify_solution(
    model: BoardModel,
    fixed_pieces: Optional[FixedPiecesInput],
    solution: SolutionDict,
) -> Tuple[bool, str]:
    """Vérifie les 4 invariants d'une solution complète indépendamment des moteurs de recherche."""
    # Invariant 1 : présence exacte des 12 pièces
    if set(solution.keys()) != set(PIECE_IDS):
        missing = sorted(set(PIECE_IDS) - set(solution.keys()))
        extra = sorted(set(solution.keys()) - set(PIECE_IDS))
        return False, f"Ensemble de pièces incorrect (manquantes={missing}, inconnues={extra})"

    # Invariant 2 & 3 : placements légaux + partition exacte des 55 cellules
    occupied = 0
    for pid in PIECE_IDS:
        p_idx = PIECE_TO_INDEX[pid]
        coords = solution[pid]
        mask = 0
        for coord in coords:
            c = model.ext_to_cell.get(tuple(coord))
            if c is None:
                return False, f"Cellule hors plateau dans la solution pour {pid} : {coord}"
            bit = 1 << c
            if mask & bit:
                return False, f"Cellule répétée dans la pièce {pid} : {coord}"
            mask |= bit

        if (p_idx, mask) not in model.lookup_placement:
            return False, f"Placement géométriquement invalide pour la pièce {pid}"
        if occupied & mask:
            return False, f"Chevauchement détecté pour la pièce {pid}"
        occupied |= mask

    if occupied != ALL_55_MASK:
        return False, f"Couverture incomplète : {occupied.bit_count()}/55 cellules couvertes"

    # Invariant 4 : respect strict des pièces initiales P_fix
    if fixed_pieces:
        for pid, expected_coords in fixed_pieces.items():
            if set(tuple(c) for c in solution[pid]) != set(tuple(c) for c in expected_coords):
                return False, f"La pièce fixée {pid} a été déplacée ou modifiée"

    return True, "OK"
