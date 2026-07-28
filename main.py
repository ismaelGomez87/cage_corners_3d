# File: main.py
import numpy as np
import pandas as pd

from mol3D_io import load_sdf
from mol3D_molecule import Molecule3D
from mol3D_geometry import Ellipsoid
# from mol3D_clustering import cluster_external_atoms



###
def print_mol_descriptors(mol3d):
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



if __name__ == "__main__":
    # sdf_path = "data/Shape_analysis_molecules_100/101504996.sdf"
    # sdf_path = "data/Shape_analysis_molecules_100/101161596.sdf"
    # sdf_path = "data/Shape_analysis_molecules_100/VOMPAQ.sdf"
    # sdf_path = "data/Shape_analysis_molecules_100/102151215.sdf"
    # sdf_path = "data/Shape_analysis_molecules_100/015505942.sdf"
    # sdf_path = "data/Shape_analysis_molecules_100/102221570.sdf"
    # sdf_path = "data/Shape_analysis_molecules_100/101377082.sdf"
    # sdf_path = "data/Shape_analysis_molecules_100/044224624.sdf"
    # sdf_path = "data/Shape_analysis_molecules_100/5251414.sdf"
    # sdf_path = "data/Shape_analysis_molecules_100/11193642.sdf"
    # sdf_path = "../cod/porosity_cod1_sdf/1001668_0.sdf"



    # sdf_path = "data/cod_filter_test_25/4031095_0.sdf"    #   Triangle with 3rd dimension structure
    # clustering_params = {"eps": 2.8, "min_samples": 1}

    # sdf_path = "data/cod_filter_test_25/4100638_0.sdf"      #   Tetrahedron with wide corners  
    # clustering_params = {"eps": 3.4, "min_samples": 1}
    
    
    # sdf_path = "data/cod_filter_test_25/4122708_0.sdf"    #   Disk with lots of external atoms
    # clustering_params = {"eps": 2.8, "min_samples": 1}  
    
    
    # sdf_path = "data/cod_filter_test_25/4120366_0.sdf"    # Lace
    # clustering_params = {"eps": 2.8, "min_samples": 1}
    
    


    #####       STRUCTURES WITH ISSUES

    # sdf_path = "data/Cage_molecules_shape_50/4020320_0_ortohedron.sdf"    #   Triangle with 3rd dimension structure; NOTE: ISSUED CASE!!!!
    # clustering_params = {"eps": 2.9, "min_samples": 1}

    

    #####       SELECTED STRUCTURES


    
    # sdf_path = "data/Cage_molecules_shape_50/4100638_0_tetrahedron.sdf"    #   Pseudo-Tetrahedron
    # clustering_params = {"eps": 3.4, "min_samples": 1}

    # sdf_path = "data/Cage_molecules_shape_50/7026079_0_triangle_sandwich.sdf"    #   Triangle with 3rd dimension structure / side openings
    # clustering_params = {"eps": 3.2, "min_samples": 1}


    # sdf_path = "data/Cage_molecules_shape_50/102211775_cube.sdf"    #   Cube structure; Interesting case to show persistence
    # clustering_params = {"eps": 1.75, "min_samples": 1}             #   

    # sdf_path = "data/cod_filter_test_25/1570863_0.sdf"    #     Actual Tetrahedron
    # clustering_params = {"eps": 2.8, "min_samples": 1}

    # sdf_path = "data/Cage_molecules_shape_50/1566543_0_square_3D_side_holes.sdf"      #   [EXAMPLE 1] Square 
    # clustering_params = {"eps": 3.0, "min_samples": 1}

    # sdf_path = "data/Cage_molecules_shape_50/16148678_prism.sdf"                      #   [EXAMPLE 2] Prism 
    # clustering_params = {"eps": 1.7, "min_samples": 3}                  

    # sdf_path = "data/Cage_molecules_shape_50/101579041_drone.sdf"                     #   [EXAMPLE 3] Drone-like structure 
    # clustering_params = {"eps": 1.6, "min_samples": 1}

    sdf_path = "data/cod_filter_test_25/1559786_0.sdf"                                #   [EXAMPLE 4] Circle with a tail 
    clustering_params = {"eps": 2.0, "min_samples": 1}

    ####

    sdf_path = "data/Cage_molecules_shape_50/100983420_belt_triangle.sdf"
    clustering_params = {"eps": 3.0, "min_samples": 1}

    
    sdf_path = "data/Cage_molecules_shape_50/7201487_0_tetrahedron_wide.sdf"            #  Particular case as one of the corners is too wide and not well identified
    clustering_params = {"eps": 5.6, "min_samples": 1}


    sdf_path = "data/Cage_molecules_shape_50/4020320_0_ortohedron.sdf"                  #   Edge case on connecting atoms (slightly bigger EPS gets it)
    clustering_params = {"eps": 2.95, "min_samples": 1}

    
    sdf_path = "data/Cage_molecules_shape_50/101199196_belt_rectangle.sdf"              #   Works with regularized fit
    clustering_params = {"eps": 1.0, "min_samples": 1}
    
    # sdf_path = "data/Cage_molecules_shape_50/101270176_rotor3.sdf"                      #   DEGENERATE ELLIPSOID!!!! Uses regularized fit algorithm
    # clustering_params = {"eps": 2.0, "min_samples": 1}                                  #   Similar edge case with border atoms. Minimum eps of 2.0 improves cluster (LCD/2 too small)
    
    # sdf_path = "data/Cage_molecules_shape_50/101377082_ortohedron.sdf"                  #   Low persistence surface atoms present
    # clustering_params = {"eps": 2.25, "min_samples": 1}                                 #   
    
    # sdf_path = "data/Cage_molecules_shape_50/101771978_prism3.sdf"                      #   This looks like it was degenerate on the previous algoritm
    # clustering_params = {"eps": 1.03, "min_samples": 1}                                 #   "Antennas" stealing all the attention. Not ideal. Eps = 2.0 has no impact

    # sdf_path = "data/Cage_molecules_shape_50/101843402_belt_rectangle.sdf"              #   Setting the minimum EPS = 2.0 fixes the corners.   
    # clustering_params = {"eps": 2.0, "min_samples": 1}                                  #   NOTE: Changing EPS seems to increase the number of atoms considered?

    sdf_path = "data/Cage_molecules_shape_50/101949067_belt_square.sdf"                 #   2 corners more than needed. EPS = 2.0 does not fix it   (2.8 does)
    clustering_params = {"eps": 2.0, "min_samples": 1}                                  #   Weak corners would vanish based on persistence criterion

    # sdf_path = "data/Cage_molecules_shape_50/101964660_belt_pentagon.sdf"               #   Apparently fixed after regularized algorithm
    # clustering_params = {"eps": 1.3, "min_samples": 1}


    # sdf_path = "data/Cage_molecules_shape_50/102211772_prism5.sdf"                      #   Perfect!
    # clustering_params = {"eps": 1.3, "min_samples": 1}

    # sdf_path = "data/Cage_molecules_shape_50/102211775_cube.sdf"                        #   Perfect!
    # clustering_params = {"eps": 1.75, "min_samples": 1}
    
    # sdf_path = "data/Cage_molecules_shape_50/102218044_belt_circle.sdf"                 #   Degenerate ellipsoid (uses PCA, does not work!!)
    # clustering_params = {"eps": 1.5, "min_samples": 1}

    # sdf_path = "data/Cage_molecules_shape_50/102284634_belt_square.sdf"                 #    Same as above
    # clustering_params = {"eps": 2.0, "min_samples": 1}

    # sdf_path = "data/Cage_molecules_shape_50/102319015_belt_rectangle.sdf"              #   Fixes @EPS = 2.8 (2 times carbon distance)
    # clustering_params = {"eps": 2.8, "min_samples": 1}                                  #   Maybe persistence-based reclassification fixes it too

    # sdf_path = "data/Cage_molecules_shape_50/102580403_prism3.sdf"                      #   EPS=2.8 is too aggresive in this case but the geometry is rather tricky
    # clustering_params = {"eps": 2.0, "min_samples": 1}                                  #   Persistence highlights the true corners quite clearly

    # sdf_path = "data/Cage_molecules_shape_50/11262018_belt_circle.sdf"                  #   This isn't actually a circle and the results make sense   
    # clustering_params = {"eps": 2.15, "min_samples": 1}                                 #   One corner potentially lost if persistence based prunning is applied

    # sdf_path = "data/Cage_molecules_shape_50/121337456_diaper.sdf"                      #   The identified corners make sense, although they are not topological vertices
    # clustering_params = {"eps": 3.6, "min_samples": 1}
    
    # sdf_path = "data/Cage_molecules_shape_50/1570863_0_full_tetrahedron.sdf"            #   Perfect!
    # clustering_params = {"eps": 2.9, "min_samples": 1}

    # sdf_path = "data/Cage_molecules_shape_50/16148678_prism.sdf"                        #   EPS=2.0 still some strange cases, EPS=2.8 too aggresive
    # clustering_params = {"eps": 2.0, "min_samples": 1}                                  #   Again, joints protrude towards the cavity thus are not found. Persistence may fix some weird cases.
    
    # sdf_path = "data/Cage_molecules_shape_50/235007_belt_square.sdf"                    #   EPS=2.8 fixes. Needs some topology / cluster combination to fully work
    # clustering_params = {"eps": 2.8, "min_samples": 1}          
    
    sdf_path = "data/Cage_molecules_shape_50/4020320_0_ortohedron.sdf"                  #   This is the well-known degenerate case 
    clustering_params = {"eps": 2.95, "min_samples": 1}
    
    # sdf_path = "data/Cage_molecules_shape_50/4108165_0_disk.sdf"                        #   LCD/2 is a bit too much here
    # clustering_params = {"eps": 5.0, "min_samples": 1}                                  #   Agressive prunning maybe?

    # sdf_path = "data/Cage_molecules_shape_50/7133774_0_star.sdf"                        #   Falls back to PCA ellipsoid, works fine!
    # clustering_params = {"eps": 3.75, "min_samples": 1}                                 #   




    #--------------------------------#
    #     CLUSTERING PARAMETERS      #
    #--------------------------------#


    # strategy = "spherical"   # or "euclidean"
    strategy = "euclidean"

    # if strategy == "euclidean":
    #     clustering_params = {"eps": 2.8, "min_samples": 1}
    # else:
    #     clustering_params = {"eps_angle": 0.20, "min_samples": 1}

    #-------------------------------#
    #   ELLIPSE PERSISTENCE PARAMS  #
    #-------------------------------#  

    use_persistence = True
    persistence_params = {
        "alpha_values": [1.00, 1.02, 1.04, 1.06, 1.08, 1.10],
        "only_current_outside": True,
        "mode": "discrete"
    }


    #-------------------------------#
    #       INITIATE EXECUTION      #
    #-------------------------------#
 
    ###     Load the molecule with failsafe
    mols = load_sdf(sdf_path, removeHs=False, sanitize=False)
    mols = ensure_iterable_mols(mols)
    mol = mols[0]

    mol3d = Molecule3D(mol)

    ###     Corner detection algorithm
    ellipsoid = mol3d.detect_corners(clustering_strategy=strategy, 
                                     clustering_params=clustering_params,
                                     use_persistence=use_persistence,
                                     persistence_params=persistence_params, 
                                     recluster_distance_threshold_factor = 0.3)


    ###     Build dataframe for atom descriptors
    coords, bonds, atom_labels, atoms_dist_df = build_atom_descriptors(mol3d.get_relevant_atoms(), mol3d.get_relevant_bond_indices())

    
    ##      Plot: Ellipsoid and atoms
    # ellipsoid.plot_with_atoms(coords, bonds=bonds, labels=atom_labels)
    ellipsoid.plot_with_atoms(molecule=mol3d, 
                              labels=atom_labels, 
                              save_path = f"results\ellipsoid_figs\{mol3d.get_name()}_ellipsoid.jpg", 
                              plot_ellipsoid=True, 
                              color_all_atoms_same = False)

    ##      Plot: Atoms with persistence
    mol3d.plot_atoms_by_persistence(mode="score")

    ###     Compute and print descriptors
    print_mol_descriptors(mol3d)
    


    

