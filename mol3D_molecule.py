# File: molecule.py
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict


from mol3D_descriptors import MoleculeDescriptors
from mol3D_geometry import Ellipsoid
from mol3D_clustering import ClusterCollection
# from old.mol3D_clustering_old import cluster_external_atoms



class Atom3D:
    """
    Represents a 3D atom with its geometrical properties.
    """
    def __init__(self, index, position, atomic_number=None):

        self._index = index
        self._local_index = None
        self._position = np.array(position)
        self._atomic_number = atomic_number

        self._classification = None
        self._cluster_label = None
        self._distance_to_ellipsoid = None
        self._persistence = None
        # self.index = index                          #   RDKit index
        # self._local_index = None                    #   Local index (post pruning)
        # self.position = np.array(position)
        # self.classification = None  # 'inside', 'outside', or 'peripheral'
        # self.distance_to_ellipsoid = None
        # self.cluster_label = None
        # self.atomic_number = atomic_number

        #   Spherical coordinate information        ~TODO: Consider individual class for it (and definetly change to getters)
        self.radial_excess = None
        self.ellipsoid_radius = None
        self.unit_direction = None
        self.theta = None
        self.phi = None
        
        # #   Ellipsoidal persistence information
        # self.persistence = None


    # --- index (RDKit) ---
    def get_index(self):
        return self._index
    
    def set_index(self, index):
        self._index = index

    # --- local index ---
    def get_local_index(self):
        return self._local_index

    def set_local_index(self, idx):
        self._local_index = idx

    # --- position ---
    def get_position(self):
        return self._position

    # --- atomic number ---
    def get_atomic_number(self):
        return self._atomic_number

    # --- classification ---
    def get_classification(self):
        return self._classification

    def set_classification(self, value):
        self._classification = value

    # --- cluster label ---
    def get_cluster_label(self):
        return self._cluster_label

    def set_cluster_label(self, value):
        self._cluster_label = value

    # --- distance ---
    def get_distance_to_ellipsoid(self):
        return self._distance_to_ellipsoid

    def set_distance_to_ellipsoid(self, value):
        self._distance_to_ellipsoid = value

    # --- persistence ---
    def get_persistence(self):
        return self._persistence

    def set_persistence(self, persistence_obj):
        self._persistence = persistence_obj


    ###
    def ensure_persistence(self, alpha_values=None):
        if self._persistence is None:
            from mol3D_persistence import AtomPersistence
            self._persistence = AtomPersistence(alpha_values=alpha_values)
        elif alpha_values is not None:
            self._persistence.alpha_values = list(alpha_values)
        return self._persistence


###-------------------------------###
###       CLASS MOLECULE 3D       ###
###-------------------------------###

class Molecule3D:

    ###  
    def __init__(self, mol, use_heavy_atoms_only=True):
        self.mol = mol
        self.atoms = []

        ##      Extract RDKit structure
        conf = mol.GetConformer()
        for i in range(mol.GetNumAtoms()):
            pos = list(conf.GetAtomPosition(i))
            atomic_number = mol.GetAtomWithIdx(i).GetAtomicNum()
            self.atoms.append(Atom3D(index=i, position=pos, atomic_number=atomic_number))

        for k, atom in enumerate(self.atoms):
            atom.set_index(k)                   # Local index

        self._name = None

        if mol.HasProp("_Name"):
            self._name = mol.GetProp("_Name")

        ##      Select relevant atoms with desired criteria
        self.use_heavy_atoms_only = use_heavy_atoms_only
        self._relevant_atoms = self._select_relevant_atoms(use_heavy_atoms_only)
        self.set_relevant_bonds()

        ##     Molecular radius
        self._molecular_radius = None

        ##      Corner clusters
        self._cluster_collection = None

        ##      Molecular descriptors
        self.descriptors = MoleculeDescriptors(self)

    ###
    def _select_relevant_atoms(self, use_heavy_atoms_only):

        heavy_atoms = None
        if use_heavy_atoms_only:
            heavy_atoms = [atom for atom in self.atoms if atom.get_atomic_number() != 1]
        
        for i in range(len(heavy_atoms)):
            heavy_atoms[i].set_local_index(i)

        # return list(self.atoms)
        return heavy_atoms if heavy_atoms is not None else list(self.atoms)
    

    ###
    def classify_atoms(self, ellipsoid):
        for atom in self.get_relevant_atoms():
            inside = ellipsoid.is_inside(atom.get_position())
            classification = 'inside' if inside else 'outside'
            atom.set_classification(classification)
            D_to_e = ellipsoid.distance(atom.get_position())
            atom.set_distance_to_ellipsoid(D_to_e)


    ###
    def reclassify_weak_corners(self, distance_threshold_factor=0.4, use='max'):
        """
        Reclassify atoms that are likely not true molecular corners based on distance and cluster content.
        Parameters:
            distance_threshold_factor: e.g. 0.4 to filter low-protruding points
            use: 'max' or 'percentile' (e.g., 95th)
        """
        outside_atoms = [atom for atom in self.get_relevant_atoms() if atom.get_classification() == 'outside']

        if not outside_atoms:
            return None

        distances = [atom.get_distance_to_ellipsoid() for atom in outside_atoms]

        if use == 'percentile':
            ref_dist = np.percentile(distances, 95)
        else:
            ref_dist = max(distances)

        cutoff = ref_dist * distance_threshold_factor

        clusters = defaultdict(list)
        for atom in outside_atoms:
            clusters[atom.get_cluster_label()].append(atom)

        for cluster_atoms in clusters.values():
            all_under_cutoff = all(atom.get_distance_to_ellipsoid() < cutoff for atom in cluster_atoms)
            if len(cluster_atoms) == 1:
                if cluster_atoms[0].get_distance_to_ellipsoid() < cutoff:
                    cluster_atoms[0].set_classification('peripheral')
            elif all_under_cutoff:
                for atom in cluster_atoms:
                    atom.set_classification('peripheral')

        return cutoff

    ###
    def detect_corners(self, 
                       clustering_strategy="euclidean", 
                       clustering_params={}, 
                       recluster_distance_threshold_factor=0.2,
                       recluster_use='max', 
                       use_persistence = False, 
                       persistence_params=None, 
                       report_mode="full",
                       apply_advanced_clustering=True):
        


        ##      (1)     Compute minimum error ellipsoid and classify atoms as internal/external
        ellipsoid = Ellipsoid()

        # ellipsoid.fit_geometric_ellipsoid(self.get_relevant_atom_coords())

        ellipsoid.fit_ellipsoid_safe(self.get_relevant_atom_coords())
        self.classify_atoms(ellipsoid)

        # cluster_external_atoms(self, ellipsoid=ellipsoid, strategy=clustering_strategy, **clustering_params)
        # self.reclassify_weak_corners(distance_threshold_factor=recluster_distance_threshold_factor, use=recluster_use)

        ##     (2)      Persistence compute (if considered)
        if use_persistence:
            params = {                                  # TODO: Define this somewhere else
                "alpha_values": None,
                "only_current_outside": True,
                "mode": "discrete"
            }

            if persistence_params is not None:
                params.update(persistence_params)

            self.compute_external_persistence(
                ellipsoid,
                alpha_values=persistence_params.get("alpha_values"),
                only_current_outside=persistence_params.get("only_current_outside", True),
                mode=persistence_params.get("mode", "discrete")
            )

        ##      (3)     Clustering

        collection = ClusterCollection.build(
            molecule=self,
            ellipsoid=ellipsoid,
            strategy=clustering_strategy,
            report_mode=report_mode,
            **clustering_params
        )
        collection.debug_correction()   # inspect first
        collection.run_correction(apply_advanced=apply_advanced_clustering)
        collection.sync_atom_labels()

        self._cluster_collection = collection   #   store the cluster collection

        # self.reclassify_weak_corners(distance_threshold_factor=recluster_distance_threshold_factor, use=recluster_use)

        return ellipsoid


    #-------------------------------------------#
    #                   GETTERS                 #
    #-------------------------------------------#

    def get_name(self):
        if self._name is not None:
            return self._name
        else:
            return "Generic molecule name"

    def get_relevant_atoms(self):
        return list(self._relevant_atoms)

    def get_relevant_atom_coords(self):
        return np.array([atom.get_position() for atom in self.get_relevant_atoms()])
    
    ###
    def get_atom_by_local_index(self, idx):
        if idx > len(self._relevant_atoms):
            print("Warning: Trying to access atom out of range")
            return None
        
        for atom in self.get_relevant_atoms():
            if atom.get_local_index() == idx:
                return atom
        
        print("Warning: No atom with given index was found")
        return None

    ###
    def get_external_atoms(self):
        return [atom for atom in self.get_relevant_atoms() if atom.get_classification() == 'outside']

    def get_external_coords(self):
        return np.array([atom.get_position() for atom in self.get_external_atoms()])

    def get_heavy_atoms(self):
        return [atom for atom in self.atoms if atom.get_atomic_number() != 1]
    
    def get_heavy_atom_coords(self):
        return np.array([atom.get_position() for atom in self.get_heavy_atoms()])

    def get_cluster_collection(self):
        return self._cluster_collection

    ###
    
    def set_relevant_bonds(self):
        '''
        Checks out whether relevant atoms are assigned, then computes relevant bonds and saves them
        '''

        relevant_atoms = self.get_relevant_atoms()
        if relevant_atoms is None:
            return None
        
        bonds = []
        for bond in self.mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()

            atom_i_id = self.atoms[i].get_local_index()
            atom_j_id = self.atoms[j].get_local_index()

            if (atom_i_id is not None) and (atom_j_id is not None):
                bonds.append((atom_i_id, atom_j_id))

        self._relevant_bonds = bonds

    
    def get_relevant_bond_indices(self):
        return self._relevant_bonds
    
    ###
    def get_molecular_radius(self):
        """
        Maximum distance from the geometric centre (centroid of relevant
        atom coordinates) to any relevant atom. Cached after first computation
        since atom positions do not change during the analysis.
        """
        if self._molecular_radius is None:
            coords          = self.get_relevant_atom_coords()
            centroid        = coords.mean(axis=0)
            distances       = np.linalg.norm(coords - centroid, axis=1)
            self._molecular_radius = float(distances.max())
        return self._molecular_radius



    
    #-------------------------------------------#
    #       SPHERICAL COORDINATES APPROACH      #
    #-------------------------------------------#

    ###
    def get_atom_ellipsoid_coords(self, atom, ellipsoid, use_ellipsoid_frame=True):
        x = atom.get_position() - ellipsoid.center

        if use_ellipsoid_frame:
            y = ellipsoid.rotation.T @ x
        else:
            y = x.copy()

        z = y / np.asarray(ellipsoid.radii, dtype=float)
        return z
    
    ###
    def get_atom_unit_direction(self, atom, ellipsoid, use_ellipsoid_frame=True):
        z = self.get_atom_ellipsoid_coords(atom, ellipsoid, use_ellipsoid_frame=use_ellipsoid_frame)
        rho = np.linalg.norm(z)

        if rho == 0:
            return None

        u = z / rho

        atom.ellipsoid_radius = rho
        atom.radial_excess = rho - 1.0
        atom.unit_direction = u

        atom.theta = np.arccos(np.clip(u[2], -1.0, 1.0))
        atom.phi = np.arctan2(u[1], u[0])

        return u

    ###
    def compute_external_atom_directions(self, ellipsoid, use_ellipsoid_frame=True):
        for atom in self.get_external_atoms():
            self.get_atom_unit_direction(atom, ellipsoid, use_ellipsoid_frame=use_ellipsoid_frame)


    #---------------------------------------#
    #       PERSISTENCE-RELATED METHODS     #
    #---------------------------------------#

    def compute_external_persistence(self, 
                                     ellipsoid, 
                                     alpha_values=None, 
                                     only_current_outside=True, 
                                     mode="discrete"):
        
        atoms = self.get_external_atoms() if only_current_outside else self.atoms

        for atom in atoms:
            persistence = atom.ensure_persistence(alpha_values=alpha_values)
            persistence.compute(
                atom_position=atom.get_position(),
                ellipsoid=ellipsoid,
                alpha_values=alpha_values,
                mode=mode
            )

    ###
    def plot_atoms_by_persistence(
        self,
        bonds=True,
        mode="score",
        cmap="viridis",
        show_colorbar=True,
        only_external=False,
        save_path=None,
        dpi=300,
        show=True
    ):
        relevant_atoms = self.get_relevant_atoms()
        coords = np.array([atom.get_position() for atom in relevant_atoms])

        valid_atoms, valid_values, missing_atoms = [], [], []

        for atom in relevant_atoms:
            if only_external and atom.get_classification() != "outside":
                missing_atoms.append(atom)
                continue

            
            if atom.get_cluster_label() == -1:
                missing_atoms.append(atom)
                continue

            persistence = atom.get_persistence()
            if persistence is None:
                missing_atoms.append(atom)
                continue

            if mode == "score":
                val = persistence.score
            elif mode == "steps":
                val = persistence.steps
            elif mode == "radial_excess":
                val = persistence.radial_excess
            elif mode == "ellipsoid_radius":
                val = persistence.ellipsoid_radius
            elif mode == "atomic_number":
                val = atom.get_atomic_number()
            else:
                raise ValueError(f"Unknown persistence mode for plotting: {mode}")

            valid_atoms.append(atom)
            valid_values.append(val)

        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")

        if missing_atoms:
            c0 = np.array([atom.get_position() for atom in missing_atoms])
            ax.scatter(c0[:, 0], c0[:, 1], c0[:, 2], color="lightgray", s=40, alpha=0.5)

        if valid_atoms:
            c1 = np.array([atom.get_position() for atom in valid_atoms])
            scatter = ax.scatter(c1[:, 0], c1[:, 1], c1[:, 2], c=valid_values, cmap=cmap, s=70)
            if show_colorbar:
                plt.colorbar(scatter, ax=ax, pad=0.1).set_label(f"Persistence: {mode}")

        if bonds:
            for i, j in self.get_relevant_bond_indices():
                atom1 = self.get_atom_by_local_index(i)
                atom2 = self.get_atom_by_local_index(j)

                if atom1 is None or atom2 is None:
                    continue

                p1, p2 = np.array(atom1.get_position()), np.array(atom2.get_position())
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color="gray", alpha=0.6)

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        plt.title(f"Molecule colored by persistence ({mode})")

        try:
            from mol3D_io import set_axes_equal
            set_axes_equal(ax)
        except Exception:
            pass

        plt.tight_layout()

        if save_path is not None:
            output_dir = os.path.dirname(save_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            plt.savefig(save_path, dpi=dpi, bbox_inches="tight")

        if show:
            plt.show()
        else:
            plt.close(fig)
    