from sklearn.cluster import DBSCAN
import numpy as np


def cluster_external_atoms_euclidean(molecule, eps=2.0, min_samples=1):
    external_atoms = molecule.get_external_atoms()
    coords = np.array([atom.get_position() for atom in external_atoms])

    if len(coords) == 0:
        return []

    clustering = DBSCAN(eps=eps, min_samples=min_samples)
    labels = clustering.fit_predict(coords)

    for atom, label in zip(external_atoms, labels):
        atom.set_cluster_label(label)

    return labels

###
def cluster_external_atoms_spherical(molecule, 
                                     ellipsoid, 
                                     eps_angle=0.20, 
                                     min_samples=1, 
                                     use_ellipsoid_frame=True, 
                                     excess_quantile=None
                                     ):
    
    external_atoms = molecule.get_external_atoms()
    if len(external_atoms) == 0:
        return []

    directions = []
    selected_atoms = []

    for atom in external_atoms:
        u = molecule.get_atom_unit_direction(
            atom,
            ellipsoid=ellipsoid,
            use_ellipsoid_frame=use_ellipsoid_frame
        )
        if u is None:
            continue

        # Optional protrusion filtration
        if excess_quantile is not None and atom.radial_excess is not None:
            pass

        directions.append(u)
        selected_atoms.append(atom)

    if len(directions) == 0:
        return []

    X = np.asarray(directions)
    dots = np.clip(X @ X.T, -1.0, 1.0)
    D = np.arccos(dots)

    clustering = DBSCAN(
        eps=eps_angle,
        min_samples=min_samples,
        metric="precomputed"
    )
    labels = clustering.fit_predict(D)

    for atom, label in zip(selected_atoms, labels):
        atom.set_cluster_label(label)

    return labels

###
def cluster_external_atoms(molecule, 
                           ellipsoid=None, 
                           strategy="euclidean", 
                           **kwargs):
    '''
    Dispatcher for selected method
    '''

    if strategy == "euclidean":
        return cluster_external_atoms_euclidean(molecule, **kwargs)
    elif strategy == "spherical":
        if ellipsoid is None:
            raise ValueError("ellipsoid is required for spherical clustering")
        return cluster_external_atoms_spherical(molecule, ellipsoid=ellipsoid, **kwargs)
    else:
        raise ValueError(f"Unknown clustering strategy: {strategy}")

