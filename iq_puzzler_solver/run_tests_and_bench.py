"""Couche 3 — Suite de tests unitaires, validation croisée, oracle 3D et benchmark comparatif."""

from __future__ import annotations

import argparse
import statistics
from typing import Dict, List, Tuple

from iq_puzzler import (
    ALL_12_PIECES_MASK,
    BOARD_SYMMETRY_ORDER,
    PIECE_IDS,
    REACHABLE_SIZES,
    BitmaskSolver,
    BoardModel,
    DLXSolver,
    GameMode,
    SolveOptions,
    SolveStatus,
    verify_solution,
)


def run_unit_tests() -> Dict[GameMode, BoardModel]:
    print("=== 1. Tests unitaires géométriques & invariants ===")
    models = {mode: BoardModel(mode) for mode in GameMode}

    # Orientations : 72 en 2D, 216 en 3D
    tot_2d_std = sum(len(o) for o in models[GameMode.STD_2D].orientations_by_piece)
    tot_2d_diag = sum(len(o) for o in models[GameMode.DIAG_2D].orientations_by_piece)
    tot_3d = sum(len(o) for o in models[GameMode.PYR_3D].orientations_by_piece)
    assert tot_2d_std == 72, f"Attendu 72 orientations 2D_STD, obtenu {tot_2d_std}"
    assert tot_2d_diag == 72, f"Attendu 72 orientations 2D_DIAG, obtenu {tot_2d_diag}"
    assert tot_3d == 216, f"Attendu 216 orientations 3D_PYR, obtenu {tot_3d}"

    # Symétrie du graphe de voisinage + degrés FCC en 3D
    for mode, m in models.items():
        assert len(m.cell_to_ext) == 55
        assert len(m.symmetries) == BOARD_SYMMETRY_ORDER[mode]
        for u in range(55):
            nb = m.neighbors_mask[u]
            while nb:
                lsb = nb & -nb
                v = lsb.bit_length() - 1
                assert (m.neighbors_mask[v] >> u) & 1, f"Graphe non symétrique en {mode}"
                nb ^= lsb

    # En 3D, le sommet (z=4, i=0, j=0) a exactement 4 voisins ; une sphère intérieure de z=1 en a 12
    m3d = models[GameMode.PYR_3D]
    apex = m3d.ext_to_cell[(4, 0, 0)]
    interior = m3d.ext_to_cell[(1, 1, 1)]
    assert m3d.neighbors_mask[apex].bit_count() == 4
    assert m3d.neighbors_mask[interior].bit_count() == 12

    # Table DP REACHABLE_SIZES : tailles 1, 2 et 6 impossibles dès le départ !
    all_reach = REACHABLE_SIZES[ALL_12_PIECES_MASK]
    assert not ((all_reach >> 1) & 1)
    assert not ((all_reach >> 2) & 1)
    assert (all_reach >> 3) & 1
    assert not ((all_reach >> 6) & 1)
    assert (all_reach >> 55) & 1

    # Validation d'entrées invalides (doublon, hors plateau, géométrie fausse, chevauchement)
    m2d = models[GameMode.STD_2D]
    solver_check = DLXSolver(m2d)
    invalid_cases = [
        {"Z": [(0, 0), (0, 1), (0, 2)]},                                   # ID inconnu
        {"A": [(0, 0), (0, 1), (0, 2)]},                                   # Mauvaise forme (I3 au lieu de V3)
        {"A": [(0, 0), (1, 0), (1, 11)]},                                  # Hors plateau
        {"A": [(0, 0), (1, 0), (1, 1)], "B": [(1, 1), (1, 2), (1, 3), (2, 1)]},  # Chevauchement en (1,1)
    ]
    for bad in invalid_cases:
        res = solver_check.solve(bad)
        assert res.status == SolveStatus.INVALID_INPUT, f"Entrée invalide non rejetée : {bad}"

    print("  [OK] Géométrie (72/216 orientations, 12-connexité FCC, DP cavités, rejets INVALID_INPUT).")
    for mode, m in models.items():
        print(f"       • {mode.value:7s} : {len(m.placement_masks):4d} placements valides")
    return models


def run_cross_validation_and_benchmark(models: Dict[GameMode, BoardModel], run_oracle_3d: bool) -> None:
    print("\n=== 2. Validation croisée & Benchmark des 4 configurations ===")
    print("  (BT-MRV, BT-MRV-CAV, DLX, DLX-CAV)")

    for mode, model in models.items():
        solvers = [
            BitmaskSolver(model, use_cavity_pruning=False),
            BitmaskSolver(model, use_cavity_pruning=True),
            DLXSolver(model, use_cavity_pruning=False),
            DLXSolver(model, use_cavity_pruning=True),
        ]

        # Récupération d'une solution de référence pour construire des défis multi-niveaux réalistes
        ref = solvers[2].solve(options=SolveOptions(find_all=False, break_symmetry=True))
        assert ref.status == SolveStatus.SOLVED
        ok, msg = verify_solution(model, None, ref.solutions[0])
        assert ok, f"Solution de référence invalide : {msg}"
        base_sol = ref.solutions[0]

        # Construction d'un défi insoluble subtil (coin isolé de 1 ou 2 cases)
        if mode == GameMode.STD_2D:
            unsolvable = {
                "A": [(0, 1), (1, 1), (1, 0)],  # enferme (0, 0) : cavité isolée de taille 1 !
                "E": [(0, 2), (0, 3), (0, 4), (0, 5), (1, 2)],
            }
        elif mode == GameMode.DIAG_2D:
            # Isole le sommet haut-gauche (x=3, y=0) en bloquant ses 2 voisins (2,1) et (4,1)
            unsolvable = {
                "C": [(2, 1), (3, 2), (4, 1), (4, 3)],
            }
        else:
            # En 3D, isole le coin (0, 0, 0) en bloquant ses 3 voisins (0,1,0), (0,0,1), (1,0,0)
            unsolvable = {
                "A": [(0, 1, 0), (1, 0, 0), (0, 0, 1)],
            }

        scenarios: List[Tuple[str, Dict, SolveOptions]] = [
            ("Starter (8 fixées)", {p: base_sol[p] for p in PIECE_IDS[:8]}, SolveOptions(find_all=False)),
            ("Expert  (4 fixées)", {p: base_sol[p] for p in PIECE_IDS[:4]}, SolveOptions(find_all=False)),
            ("Wizard  (2 fixées)", {p: base_sol[p] for p in PIECE_IDS[:2]}, SolveOptions(find_all=False)),
            ("Sous-contraint (<=20 sols)", {p: base_sol[p] for p in PIECE_IDS[:3]}, SolveOptions(find_all=True, max_solutions=20)),
            ("Insoluble (cavité piège)", unsolvable, SolveOptions(find_all=False)),
            ("Plateau vide (1re sol)", {}, SolveOptions(find_all=False, break_symmetry=True)),
        ]

        print(f"\n--- Mode {mode.value} ---")
        header = f"{'Scénario':28s} | {'Moteur':10s} | {'Statut':10s} | {'Sols':4s} | {'Temps(ms)':9s} | {'Nœuds':8s} | {'Backtracks':10s}"
        print(header)
        print("-" * len(header))

        for label, fixed, opts in scenarios:
            statuses = set()
            sol_counts = set()
            for solver in solvers:
                # 3 répétitions pour stabiliser les temps courts (médiane)
                times = []
                last_res = None
                for _ in range(3):
                    last_res = solver.solve(fixed, opts)
                    times.append(last_res.metrics.elapsed_ms)
                assert last_res is not None
                for sol in last_res.solutions:
                    ok, msg = verify_solution(model, fixed, sol)
                    assert ok, f"[{mode.value}/{solver.name}] Solution invalide : {msg}"

                statuses.add(last_res.status)
                sol_counts.add(last_res.metrics.solutions_found)
                med_ms = statistics.median(times)
                print(
                    f"{label:28s} | {solver.name:10s} | {last_res.status.value:10s} | "
                    f"{last_res.metrics.solutions_found:4d} | {med_ms:9.3f} | "
                    f"{last_res.metrics.nodes_visited:8d} | {last_res.metrics.backtracks:10d}"
                )

            assert len(statuses) == 1, f"Divergence de statut sur {mode.value}/{label} : {statuses}"
            if opts.find_all:
                assert len(sol_counts) == 1, f"Divergence de comptage sur {mode.value}/{label} : {sol_counts}"

        # Aperçu visuel d'une solution dans le repère du livret
        print(f"\nExemple de solution ({mode.value}) :")
        print(model.format_solution(base_sol))

    # Validation par oracle exact 3D (4 360 solutions uniques / 34 880 brutes)
    if run_oracle_3d:
        print("\n=== 3. Validation par Oracle Exact — 3D Pyramide (plateau vide) ===")
        m3d = models[GameMode.PYR_3D]
        dlx = DLXSolver(m3d, use_cavity_pruning=False)
        res_sym = dlx.solve(
            fixed_pieces=None,
            options=SolveOptions(find_all=True, max_solutions=0, break_symmetry=True),
        )
        print(
            f"  [DLX + Symétrie D4] {res_sym.metrics.solutions_found} solutions uniques "
            f"en {res_sym.metrics.elapsed_ms:.1f} ms ({res_sym.metrics.nodes_visited} nœuds)"
        )
        assert res_sym.metrics.solutions_found == 4360, (
            f"Oracle 3D échoué : attendu 4360, obtenu {res_sym.metrics.solutions_found}"
        )
        print("  [OK] Oracle 3D EXACT validé (4 360 solutions uniques modulo D4) !")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tests & Benchmarks du solveur IQ Puzzler Pro.")
    parser.add_argument(
        "--skip-oracle-3d",
        action="store_true",
        help="Ne pas exécuter l'énumération exhaustive de l'oracle 3D (4 360 solutions).",
    )
    args = parser.parse_args()

    models = run_unit_tests()
    run_cross_validation_and_benchmark(models, run_oracle_3d=not args.skip_oracle_3d)


if __name__ == "__main__":
    main()
