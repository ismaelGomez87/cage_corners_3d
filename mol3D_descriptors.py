from collections import defaultdict
from rdkit.Chem import GetPeriodicTable
import numpy as np

class MoleculeDescriptors:
    def __init__(self, molecule):
        self.molecule = molecule
        self.ptable = GetPeriodicTable()

    def _require_external_atoms(method):
        def wrapper(self, *args, **kwargs):
            if not any(atom.get_classification() == 'outside' for atom in self.molecule.get_relevant_atoms()):
                return 0
            return method(self, *args, **kwargs)
        return wrapper

    # def _require_external_atoms(method):
        # def wrapper(self, *args, **kwargs):
        #     if not any(atom.get_classification() == 'outside' for atom in self.molecule.atoms):
        #         return 0
        #     return method(self, *args, **kwargs)
        # return wrapper

    @_require_external_atoms
    def number_of_corners(self):
        # labels = [atom.get_cluster_label() for atom in self.molecule.atoms if atom.get_classification() == 'outside']
        labels = [atom.get_cluster_label() for atom in self.molecule.get_relevant_atoms() if atom.get_classification() == 'outside']
        return len(set(labels) - {-1})  # exclude noise

    @_require_external_atoms
    def molecular_elongation_flat(self, ellipsoid):
        r = sorted(ellipsoid.radii)
        print(r)
        return round(r[-1] / r[1], 2) if r[0] > 0 else None

    @_require_external_atoms
    def molecular_elongation(self, ellipsoid):
        r = sorted(ellipsoid.radii)
        return round(r[-1] / r[0], 2) if r[0] > 0 else None

    @_require_external_atoms
    def corner_regularity(self):
        return self.molecule.descriptors.corner_cardinality_avg()/self.molecule.descriptors.corner_cardinality_max()

    @_require_external_atoms
    def corner_cardinality_max(self):
        clusters = defaultdict(list)
        # for atom in self.molecule.atoms:
        for atom in self.molecule.get_relevant_atoms():
            if atom.get_classification() == 'outside' and atom.get_cluster_label() != -1:
                clusters[atom.get_cluster_label()].append(atom)
        return max((len(atoms) for atoms in clusters.values()), default=0)

    @_require_external_atoms
    def corner_cardinality_avg(self):
        clusters = defaultdict(list)
        # for atom in self.molecule.atoms:
        for atom in self.molecule.get_relevant_atoms():
            if atom.get_classification() == 'outside' and atom.get_cluster_label() != -1:
                clusters[atom.get_cluster_label()].append(atom)
        sizes = [len(atoms) for atoms in clusters.values()]
        return round(np.mean(sizes), 2) if sizes else 0

    @_require_external_atoms
    def corner_weight_max(self):
        clusters = defaultdict(list)
        # for atom in self.molecule.atoms:
        for atom in self.molecule.get_relevant_atoms():
            if atom.get_classification() == 'outside' and atom.get_cluster_label() != -1:
                clusters[atom.get_cluster_label()].append(atom)
        weights = [sum(self.ptable.GetAtomicWeight(a.get_atomic_number()) for a in group) for group in clusters.values()]
        return round(max(weights, default=0), 2)

    @_require_external_atoms
    def corner_weight_avg(self):
        clusters = defaultdict(list)
        # for atom in self.molecule.atoms:
        for atom in self.molecule.get_relevant_atoms():
            if atom.get_classification() == 'outside' and atom.get_cluster_label() != -1:
                clusters[atom.get_cluster_label()].append(atom)
        weights = [sum(self.ptable.GetAtomicWeight(a.get_atomic_number()) for a in group) for group in clusters.values()]
        return round(np.mean(weights), 2) if weights else 0

    @_require_external_atoms
    def relative_corner_weight(self):
        # total = sum(self.ptable.GetAtomicWeight(a.get_atomic_number()) for a in self.molecule.atoms)
        # corner = sum(self.ptable.GetAtomicWeight(a.get_atomic_number()) for a in self.molecule.atoms if a.classification == 'outside')
        total = sum(self.ptable.GetAtomicWeight(a.get_atomic_number()) for a in self.molecule.get_relevant_atoms())
        corner = sum(self.ptable.GetAtomicWeight(a.get_atomic_number()) for a in self.molecule.get_relevant_atoms() if a.get_classification() == 'outside')
        return round(corner / total, 2) if total > 0 else None
    
    @_require_external_atoms
    def max_external_distance(self):
        return round(
                # max((atom.get_distance_to_ellipsoid() for atom in self.molecule.atoms if atom.get_classification() == 'outside'), default=None),
                max((atom.get_distance_to_ellipsoid() for atom in self.molecule.get_relevant_atoms() 
                     if atom.get_classification() == 'outside'), default=None),
                2)

    def max_internal_distance(self):
        # internal = [atom.get_distance_to_ellipsoid() for atom in self.molecule.atoms if atom.get_classification() == 'inside']
        internal = [atom.get_distance_to_ellipsoid() for atom in self.molecule.get_relevant_atoms() if atom.get_classification() == 'inside']
        return round(max(internal, default=None), 2)

    def external_internal_distance_ratio(self):
        ext = self.max_external_distance()
        intn = self.max_internal_distance()
        if ext is None or intn is None or intn == 0:
            return None
        return round(ext / intn, 2)
