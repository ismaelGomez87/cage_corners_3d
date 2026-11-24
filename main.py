# File: main.py
from pathlib import Path

import numpy as np
import pandas as pd

from mol3D_io import load_sdf
from mol3D_molecule import Molecule3D
from mol3D_geometry import Ellipsoid
# from mol3D_clustering import cluster_external_atoms


# ═══════════════════════════════════════════════════════════════════════════════
#   AUXILIARY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════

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
            "External/internal distance ratio",
            "Corner atom count variance",
            "Corner mass variance"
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
            mol3d.descriptors.external_internal_distance_ratio(),
            mol3d.descriptors.corner_atom_count_variance(),
            mol3d.descriptors.corner_mass_variance()
        ]
    })

    print("\nMolecular descriptors")
    print(descriptor_table.to_string(index=False))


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
#   RUN A SINGLE MOLECULE
# ═══════════════════════════════════════════════════════════════════════════════

def run_molecule(sdf_path, clustering_params=None, strategy="euclidean",
                  use_persistence=True, persistence_params=None, show_plots=True,
                  apply_advanced_clustering=True, report_mode="full",
                  plot_ellipsoid=True):
    """
    Loads an SDF file by path and runs the full corner detection pipeline
    on it. Mirrors mol3D_testing.run_case, but takes a direct file path
    instead of a predefined test-case registry entry.

    Parameters
    ----------
    sdf_path : str
        Path to the SDF file to analyze.
    clustering_params : dict, optional
        Parameters passed to the clustering strategy (e.g. {"eps": 2.8,
        "min_samples": 1}). Defaults to {}, letting the clustering
        strategy auto-determine its own parameters.
    apply_advanced_clustering : bool
        If False, Stage 1 (split correction) and Stage 2 (weak cluster
        correction) are skipped. Useful for baseline / before-after figures.
    report_mode : {'full', 'compact', 'none'}
        Verbosity of the correction report.
    """
    if clustering_params is None:
        clustering_params = {}

    if persistence_params is None:
        persistence_params = {
            "alpha_values": [1.00, 1.02, 1.04, 1.06, 1.08, 1.10],
            "only_current_outside": True,
            "mode": "discrete"
        }

    print("\n" + "═" * 60)
    print(f"  {sdf_path}")
    print(f"  params                    : {clustering_params}")
    print(f"  apply_advanced_clustering : {apply_advanced_clustering}")
    print(f"  report_mode               : {report_mode}")
    print("═" * 60)

    mols  = ensure_iterable_mols(load_sdf(sdf_path, removeHs=False, sanitize=False))
    mol   = mols[0]
    mol3d = Molecule3D(mol)

    ellipsoid = mol3d.detect_corners(
        clustering_strategy=strategy,
        clustering_params=clustering_params,
        use_persistence=use_persistence,
        persistence_params=persistence_params,
        recluster_distance_threshold_factor=0.3,
        apply_advanced_clustering=apply_advanced_clustering,
        report_mode=report_mode
    )

    coords, bonds, atom_labels, atoms_dist_df = build_atom_descriptors(
        mol3d.get_relevant_atoms(),
        mol3d.get_relevant_bond_indices()
    )

    if show_plots:
        # Filename encodes whether advanced clustering was applied — useful
        # for keeping baseline vs corrected figures side by side
        suffix = "_advanced" if apply_advanced_clustering else "_baseline"
        fig_dir = Path("results") / "ellipsoid_figs"
        fig_dir.mkdir(parents=True, exist_ok=True)
        save_path = fig_dir / f"{mol3d.get_name()}{suffix}_ellipsoid.jpg"
        ellipsoid.plot_with_atoms(
            molecule=mol3d,
            labels=atom_labels,
            save_path=str(save_path),
            plot_ellipsoid=plot_ellipsoid,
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
        description="Run cage-molecule corner detection on a given SDF file."
    )
    parser.add_argument(
        "sdf_path",
        help="Path to the SDF file to analyze."
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=None,
        help="Clustering eps (passed through clustering_params). "
             "Omit to let the clustering strategy auto-determine it."
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=None,
        help="Clustering min_samples (passed through clustering_params)."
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
    parser.add_argument(
        "--no-advanced-clustering",
        action="store_true",
        help="Skip Stage 1 and Stage 2 corrections. Leaves raw DBSCAN clusters. "
             "Useful for generating baseline figures for before/after comparison."
    )
    parser.add_argument(
        "--report",
        choices=["full", "compact", "none"],
        default="full",
        help="Verbosity of the correction report. Default 'full'."
    )
    parser.add_argument(
        "--no-ellipsoid",
        action="store_true",
        help="Skip drawing the fitted ellipsoid on the plot. "
             "Atoms and bonds are still shown."
    )
    args = parser.parse_args()

    clustering_params = {}
    if args.eps is not None:
        clustering_params["eps"] = args.eps
    if args.min_samples is not None:
        clustering_params["min_samples"] = args.min_samples

    run_molecule(
        args.sdf_path,
        clustering_params=clustering_params,
        strategy=args.strategy,
        use_persistence=not args.no_persistence,
        show_plots=not args.no_plots,
        apply_advanced_clustering=not args.no_advanced_clustering,
        report_mode=args.report,
        plot_ellipsoid=not args.no_ellipsoid
    )
