# File: main.py
import numpy as np
import pandas as pd

from mol3D_io import load_sdf
from mol3D_molecule import Molecule3D
from mol3D_geometry import Ellipsoid
# from mol3D_clustering import cluster_external_atoms





# ═══════════════════════════════════════════════════════════════════════════════
#   TEST CASE REGISTRY
# ═══════════════════════════════════════════════════════════════════════════════
# Each case has:
#   - test_id : short numerical code (e.g. "test_01")
#   - name    : human-readable identifier (e.g. "cube")
#   - path    : SDF file path (basename also usable as lookup key)
#   - params  : clustering parameters
#   - note    : optional description
#
# The registry can be queried by any of the three keys: test_id, name, or
# the basename of the file (without extension).

TEST_CASES = [
    # ── Selected structures (with EXAMPLE labels) ────────────────────────
    {"test_id": "test_01", "name": "tetrahedron_pseudo",
     "path":   "data/Cage_molecules_shape_50/4100638_0_tetrahedron.sdf",
     "params": {"eps": 3.4, "min_samples": 1},
     "note":   "Pseudo-tetrahedron"},

    {"test_id": "test_02", "name": "triangle_sandwich",
     "path":   "data/Cage_molecules_shape_50/7026079_0_triangle_sandwich.sdf",
     "params": {"eps": 3.2, "min_samples": 1},
     "note":   "Triangle with 3D structure / side openings"},

    {"test_id": "test_03", "name": "cube_persistence_demo",
     "path":   "data/Cage_molecules_shape_50/102211775_cube.sdf",
     "params": {"eps": 1.75, "min_samples": 1},
     "note":   "Cube structure — interesting case to show persistence"},

    {"test_id": "test_04", "name": "tetrahedron_actual",
     "path":   "data/cod_filter_test_25/1570863_0.sdf",
     "params": {"eps": 2.8, "min_samples": 1},
     "note":   "Actual tetrahedron"},

    {"test_id": "test_05", "name": "square_3d",
     "path":   "data/Cage_molecules_shape_50/1566543_0_square_3D_side_holes.sdf",
     "params": {"eps": 3.0, "min_samples": 1},
     "note":   "[EXAMPLE 1] Square with side holes"},

    {"test_id": "test_06", "name": "prism_example",
     "path":   "data/Cage_molecules_shape_50/16148678_prism.sdf",
     "params": {"eps": 1.7, "min_samples": 3},
     "note":   "[EXAMPLE 2] Prism"},

    {"test_id": "test_07", "name": "drone",
     "path":   "data/Cage_molecules_shape_50/101579041_drone.sdf",
     "params": {"eps": 1.6, "min_samples": 1},
     "note":   "[EXAMPLE 3] Drone-like structure"},

    {"test_id": "test_08", "name": "circle_tail",
     "path":   "data/cod_filter_test_25/1559786_0.sdf",
     "params": {"eps": 2.0, "min_samples": 1},
     "note":   "[EXAMPLE 4] Circle with a tail"},

    # ── Additional structures and edge cases ─────────────────────────────
    {"test_id": "test_09", "name": "belt_triangle",
     "path":   "data/Cage_molecules_shape_50/100983420_belt_triangle.sdf",
     "params": {"eps": 3.0, "min_samples": 1}},

    {"test_id": "test_10", "name": "tetrahedron_wide",
     "path":   "data/Cage_molecules_shape_50/7201487_0_tetrahedron_wide.sdf",
     "params": {"eps": 5.6, "min_samples": 1},
     "note":   "Wide corner not well identified"},

    {"test_id": "test_11", "name": "orthohedron_edge_v1",
     "path":   "data/Cage_molecules_shape_50/4020320_0_ortohedron.sdf",
     "params": {"eps": 2.95, "min_samples": 1},
     "note":   "Edge case on connecting atoms (slightly bigger EPS gets it)"},

    {"test_id": "test_12", "name": "belt_rectangle_regularized",
     "path":   "data/Cage_molecules_shape_50/101199196_belt_rectangle.sdf",
     "params": {"eps": 1.0, "min_samples": 1},
     "note":   "Works with regularized fit"},

    {"test_id": "test_13", "name": "rotor3_degenerate",
     "path":   "data/Cage_molecules_shape_50/101270176_rotor3.sdf",
     "params": {"eps": 2.0, "min_samples": 1},
     "note":   "DEGENERATE ELLIPSOID — uses regularized fit algorithm. "
              "Similar edge case with border atoms. Minimum eps of 2.0 "
              "improves cluster (LCD/2 too small)"},

    {"test_id": "test_14", "name": "orthohedron_low_persistence",
     "path":   "data/Cage_molecules_shape_50/101377082_ortohedron.sdf",
     "params": {"eps": 2.25, "min_samples": 1},
     "note":   "Low persistence surface atoms present"},

    {"test_id": "test_15", "name": "prism3_antennas",
     "path":   "data/Cage_molecules_shape_50/101771978_prism3.sdf",
     "params": {"eps": 1.03, "min_samples": 1},
     "note":   "Was degenerate on previous algorithm. 'Antennas' stealing "
              "attention — not ideal. Eps=2.0 has no impact"},

    {"test_id": "test_16", "name": "belt_rectangle_eps2",
     "path":   "data/Cage_molecules_shape_50/101843402_belt_rectangle.sdf",
     "params": {"eps": 2.0, "min_samples": 1},
     "note":   "Setting minimum EPS=2.0 fixes the corners. "
              "NOTE: Changing EPS seems to increase atoms considered?"},

    {"test_id": "test_17", "name": "belt_square_extra_corners",
     "path":   "data/Cage_molecules_shape_50/101949067_belt_square.sdf",
     "params": {"eps": 2.0, "min_samples": 1},
     "note":   "2 extra corners; EPS=2.0 does not fix (2.8 does). "
              "Weak corners would vanish based on persistence criterion"},

    {"test_id": "test_18", "name": "belt_pentagon",
     "path":   "data/Cage_molecules_shape_50/101964660_belt_pentagon.sdf",
     "params": {"eps": 1.3, "min_samples": 1},
     "note":   "Apparently fixed after regularized algorithm"},

    {"test_id": "test_19", "name": "prism5",
     "path":   "data/Cage_molecules_shape_50/102211772_prism5.sdf",
     "params": {"eps": 1.3, "min_samples": 1},
     "note":   "Perfect!"},

    # {"test_id": "test_20", "name": "cube",                                # Duplicate of Case 03
    #  "path":   "data/Cage_molecules_shape_50/102211775_cube.sdf",
    #  "params": {"eps": 1.75, "min_samples": 1},
    #  "note":   "Perfect!"},

    {"test_id": "test_21", "name": "belt_circle_degenerate",
     "path":   "data/Cage_molecules_shape_50/102218044_belt_circle.sdf",
     "params": {"eps": 1.5, "min_samples": 1},
     "note":   "Degenerate ellipsoid (uses PCA, does not work!!)"},

    {"test_id": "test_22", "name": "belt_square_degenerate",
     "path":   "data/Cage_molecules_shape_50/102284634_belt_square.sdf",
     "params": {"eps": 2.0, "min_samples": 1},
     "note":   "Same as belt_circle_degenerate — PCA fallback fails"},

    {"test_id": "test_23", "name": "belt_rectangle_eps28",
     "path":   "data/Cage_molecules_shape_50/102319015_belt_rectangle.sdf",
     "params": {"eps": 2.8, "min_samples": 1},
     "note":   "Fixes @EPS=2.8 (2x carbon distance). "
              "Maybe persistence-based reclassification fixes it too"},

    {"test_id": "test_24", "name": "prism3_tricky",
     "path":   "data/Cage_molecules_shape_50/102580403_prism3.sdf",
     "params": {"eps": 2.0, "min_samples": 1},
     "note":   "EPS=2.8 too aggressive; geometry is tricky. "
              "Persistence highlights the true corners quite clearly"},

    {"test_id": "test_25", "name": "belt_circle_not_actually",
     "path":   "data/Cage_molecules_shape_50/11262018_belt_circle.sdf",
     "params": {"eps": 2.15, "min_samples": 1},
     "note":   "Not actually a circle — results make sense. "
              "One corner potentially lost if persistence pruning applied"},

    {"test_id": "test_26", "name": "diaper",
     "path":   "data/Cage_molecules_shape_50/121337456_diaper.sdf",
     "params": {"eps": 3.6, "min_samples": 1},
     "note":   "Identified corners make sense, though not topological vertices"},

    {"test_id": "test_27", "name": "tetrahedron_full",
     "path":   "data/Cage_molecules_shape_50/1570863_0_full_tetrahedron.sdf",
     "params": {"eps": 2.9, "min_samples": 1},
     "note":   "Perfect!"},

    # {"test_id": "test_28", "name": "prism_extended",                              # Duplicate of 06
    #  "path":   "data/Cage_molecules_shape_50/16148678_prism.sdf",
    #  "params": {"eps": 2.0, "min_samples": 1},
    #  "note":   "EPS=2.0 still some strange cases; EPS=2.8 too aggressive. "
    #           "Joints protrude towards cavity — not found. "
    #           "Persistence may fix some weird cases"},

    {"test_id": "test_29", "name": "belt_square_topology",
     "path":   "data/Cage_molecules_shape_50/235007_belt_square.sdf",
     "params": {"eps": 2.8, "min_samples": 1},
     "note":   "EPS=2.8 fixes. Needs topology/cluster combination to fully work"},

    # {"test_id": "test_30", "name": "orthohedron_degenerate",                          # Duplicate of 11
    #  "path":   "data/Cage_molecules_shape_50/4020320_0_ortohedron.sdf",
    #  "params": {"eps": 2.95, "min_samples": 1},
    #  "note":   "Well-known degenerate case (duplicate of test_11 for reference)"},

    {"test_id": "test_31", "name": "disk_lcd_issue",
     "path":   "data/Cage_molecules_shape_50/4108165_0_disk.sdf",
     "params": {"eps": 5.0, "min_samples": 1},
     "note":   "LCD/2 a bit too much here. Aggressive pruning maybe?"},

    {"test_id": "test_32", "name": "star_pca_fallback",
     "path":   "data/Cage_molecules_shape_50/7133774_0_star.sdf",
     "params": {"eps": 3.75, "min_samples": 1},
     "note":   "Falls back to PCA ellipsoid, works fine!"},

     {"test_id": "test_33", "name": "belt_triangle_small",
     "path":   "data/Cage_molecules_shape_50/101124917_belt_triangle.sdf",
     "params": {"eps": 2.0, "min_samples": 1},
     "note":   "LCD_HA = 1.05"},

    {"test_id": "test_34", "name": "belt_square_101161596",
     "path":   "data/Cage_molecules_shape_50/101161596_belt_square.sdf",
     "params": {"eps": 2.08, "min_samples": 1},
     "note":   "LCD_HA = 4.15"},

    {"test_id": "test_35", "name": "belt_triangle_101243160",
     "path":   "data/Cage_molecules_shape_50/101243160_belt_triangle.sdf",
     "params": {"eps": 2.00, "min_samples": 1},
     "note":   "LCD_HA = 3.99"},

    {"test_id": "test_36", "name": "orthohedron_101377081",
     "path":   "data/Cage_molecules_shape_50/101377081_ortohedron.sdf",
     "params": {"eps": 2.23, "min_samples": 1},
     "note":   "LCD_HA = 4.46 — sister molecule to 101377082"},

    {"test_id": "test_37", "name": "prism5_101402793",
     "path":   "data/Cage_molecules_shape_50/101402793_prism5.sdf",
     "params": {"eps": 2.0, "min_samples": 1},
     "note":   "LCD_HA = 2.08"},

    {"test_id": "test_38", "name": "lace",
     "path":   "data/Cage_molecules_shape_50/4120366_0_lace.sdf",
     "params": {"eps": 2.93, "min_samples": 1},
     "note":   "LCD_HA = 5.85 — lace-like structure"},

    {"test_id": "test_39", "name": "tetrahedron_heavy_corner",
     "path":   "data/Cage_molecules_shape_50/4343103_0_tetrahedron_heavy_corner.sdf",
     "params": {"eps": 3.10, "min_samples": 1},
     "note":   "LCD = 6.21 (HA missing) — tetrahedron with heavy corner"},

    {"test_id": "test_40", "name": "large_sinusoidal",
     "path":   "data/Cage_molecules_shape_50/44224624_large_sinusoidal.sdf",
     "params": {"eps": 3.41, "min_samples": 1},
     "note":   "LCD = 6.81 (HA missing) — large sinusoidal cage"},

    {"test_id": "test_41", "name": "belt_pentagon_44598704",
     "path":   "data/Cage_molecules_shape_50/44598704_belt_pentagon.sdf",
     "params": {"eps": 2.0, "min_samples": 1},
     "note":   "LCD_HA = 2.12"},

    {"test_id": "test_42", "name": "cup_58224491",
     "path":   "data/Cage_molecules_shape_50/58224491_cup.sdf",
     "params": {"eps": 2.0, "min_samples": 1},
     "note":   "LCD_HA = 1.81"},

    {"test_id": "test_43", "name": "cup_60055778",
     "path":   "data/Cage_molecules_shape_50/60055778_cup.sdf",
     "params": {"eps": 2.0, "min_samples": 1},
     "note":   "LCD_HA = 1.69"},

    {"test_id": "test_44", "name": "belt_pentagon_71573529",
     "path":   "data/Cage_molecules_shape_50/71573529_belt_pentagon.sdf",
     "params": {"eps": 2.0, "min_samples": 1},
     "note":   "LCD_HA = 2.68"}

    # ── Add new cases here ───────────────────────────────────────────────
]

def find_case(key):
    """
    Locates a test case by any of its lookup keys: test_id, name, or the
    SDF basename (with or without .sdf extension).
    Returns the case dict, or raises KeyError with the list of available keys.
    """
    import os
    key_norm = key.lower().strip()
    key_norm = key_norm[:-4] if key_norm.endswith(".sdf") else key_norm

    for case in TEST_CASES:
        basename = os.path.splitext(os.path.basename(case["path"]))[0].lower()
        if key_norm in {case["test_id"].lower(),
                        case["name"].lower(),
                        basename}:
            return case

    # Not found — show what's available
    lines = ["Available test cases:"]
    for case in TEST_CASES:
        basename = os.path.splitext(os.path.basename(case["path"]))[0]
        note     = f"  — {case['note']}" if case.get("note") else ""
        lines.append(f"  {case['test_id']:<10} {case['name']:<32} "
                     f"({basename}){note}")
    raise KeyError(f"Unknown test case '{key}'.\n" + "\n".join(lines))


# ═══════════════════════════════════════════════════════════════════════════════
#   AUXILIARY FUNCTIONS FOR TESTING
# ═══════════════════════════════════════════════════════════════════════════════

###
def print_mol_descriptors(mol3d, ellipsoid):
    descriptor_table = pd.DataFrame({
        "Descriptor": [
            "Corners",
            "Flat elongation",
            "Elongation",
            "Corner regularity",
            "Corner cardinality (max)",
            "Corner cardinality (avg)",
            "Corner weight (max)",
            "Corner weight (avg)",
            "Relative corner weight",
            "Maximum external distance",
            "Maximum internal distance",
            "External/internal distance ratio"
        ],
        "Value": [
            mol3d.descriptors.number_of_corners(),
            mol3d.descriptors.molecular_elongation_flat(ellipsoid),     # 1st vs 2nd radii
            mol3d.descriptors.molecular_elongation(ellipsoid),
            mol3d.descriptors.corner_regularity(),
            mol3d.descriptors.corner_cardinality_max(),
            mol3d.descriptors.corner_cardinality_avg(),
            mol3d.descriptors.corner_weight_max(),
            mol3d.descriptors.corner_weight_avg(),
            mol3d.descriptors.relative_corner_weight(),
            mol3d.descriptors.max_external_distance(),
            mol3d.descriptors.max_internal_distance(),
            mol3d.descriptors.external_internal_distance_ratio()
        ]
    })

    print("\nMolecular descriptors")
    print(descriptor_table.to_string(index=False))

###
def build_atom_descriptors(atoms, bonds):
    """
    Build coordinates, labels, and a dataframe of atom descriptors
    from a given list of atoms and bonds.

    Parameters
    ----------
    atoms : list[Atom3D]
    bonds : list[tuple[int, int]]

    Returns
    -------
    coords : np.ndarray
    bonds : list[tuple[int, int]]
    atom_labels : list[int]
    atoms_dist_df : pd.DataFrame
    """

    coords = np.array([atom.get_position() for atom in atoms])

    atom_labels = [
        atom.get_cluster_label() if atom.get_classification() == 'outside' else -2
        for atom in atoms
    ]

    outside_atoms = [atom for atom in atoms if atom.get_classification() == 'outside']

    atoms_dist_df = pd.DataFrame({
        'atom_index': [atom.get_local_index() for atom in outside_atoms],
        'distance_to_ellipsoid': [atom.get_distance_to_ellipsoid() for atom in outside_atoms],
        'cluster_label': [atom.get_cluster_label() for atom in outside_atoms],
        'classification': [atom.get_classification() for atom in outside_atoms],
        'persistence_steps': [
            atom.get_persistence().get_steps() if getattr(atom, "persistence", None) is not None else None
            for atom in outside_atoms
        ],
        'persistence_score': [
            atom.get_persistence().get_score() if getattr(atom, "persistence", None) is not None else None
            for atom in outside_atoms
        ],
    })

    return coords, bonds, atom_labels, atoms_dist_df


def ensure_iterable_mols(mols):
    if mols is None:
        return []

    if isinstance(mols, list):
        return mols

    return [mols]


# ═══════════════════════════════════════════════════════════════════════════════
#   RUN A SINGLE CASE
# ═══════════════════════════════════════════════════════════════════════════════

def run_case(key, strategy="euclidean", use_persistence=True,
             persistence_params=None, show_plots=True):
    """
    Loads a test case by test_id, name, or SDF basename and runs the full
    corner detection pipeline.
    """
    case = find_case(key)

    print("\n" + "═" * 60)
    print(f"  [{case['test_id']}] {case['name']}")
    if case.get("note"):
        print(f"  {case['note']}")
    print(f"  path   : {case['path']}")
    print(f"  params : {case['params']}")
    print("═" * 60)

    if persistence_params is None:
        persistence_params = {
            "alpha_values": [1.00, 1.02, 1.04, 1.06, 1.08, 1.10],
            "only_current_outside": True,
            "mode": "discrete"
        }

    mols  = ensure_iterable_mols(load_sdf(case["path"],
                                          removeHs=False, sanitize=False))
    mol   = mols[0]
    mol3d = Molecule3D(mol)

    ellipsoid = mol3d.detect_corners(
        clustering_strategy=strategy,
        clustering_params=case["params"],
        use_persistence=use_persistence,
        persistence_params=persistence_params,
        recluster_distance_threshold_factor=0.3
    )

    coords, bonds, atom_labels, atoms_dist_df = build_atom_descriptors(
        mol3d.get_relevant_atoms(),
        mol3d.get_relevant_bond_indices()
    )

    if show_plots:
        ellipsoid.plot_with_atoms(
            molecule=mol3d,
            labels=atom_labels,
            save_path=f"results/ellipsoid_figs/{mol3d.get_name()}_ellipsoid.jpg",
            plot_ellipsoid=True,
            color_all_atoms_same=False
        )
        mol3d.plot_atoms_by_persistence(mode="score")

    print_mol_descriptors(mol3d, ellipsoid)
    return mol3d, ellipsoid, atoms_dist_df


# ═══════════════════════════════════════════════════════════════════════════════
#   MAIN — COMMAND LINE ENTRY
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run cage-molecule corner detection on a test case."
    )
    parser.add_argument(
        "case",
        nargs="?",
        default=None,
        help="Test case identifier — test_id (e.g. 'test_03'), "
             "name (e.g. 'cube'), or SDF basename. "
             "Omit to list all available cases."
    )
    parser.add_argument(
        "--strategy",
        default="euclidean",
        choices=["euclidean", "spherical"],
        help="Clustering strategy (default: euclidean)"
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating plots"
    )
    parser.add_argument(
        "--no-persistence",
        action="store_true",
        help="Disable persistence computation"
    )
    args = parser.parse_args()

    if args.case is None:
        # No case given — show the list
        try:
            find_case("__list__")
        except KeyError as e:
            print(str(e))
    else:
        run_case(
            args.case,
            strategy=args.strategy,
            use_persistence=not args.no_persistence,
            show_plots=not args.no_plots
        )