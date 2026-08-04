# File: mol3D_clustering_v2.py
#
# Alternative implementation of cluster detection and correction for 3D cage
# molecules. Same public interface as mol3D_clustering.py — differs only in
# the Stage 1 split-detection algorithm, which uses coherent sorted-gap
# analysis on three independent metrics (distance, atom count, topology)
# instead of MAD Z-score on nearest-neighbour distances.
#
# Structure:
#   CorrectionAction      — single logged correction event
#   CorrectionReport      — full audit trail for one molecule
#   Cluster               — group of external atoms forming one corner
#   ClusterCollection     — orchestrates clustering + second-round correction
#
# To use instead of mol3D_clustering.py:
#     from mol3D_clustering_v2 import ClusterCollection

import warnings
import numpy as np
from collections import defaultdict, deque
from sklearn.cluster import DBSCAN


# Chemical noise floor — bond lengths never fall below ~1.0 Å in practice,
# so any gap that would isolate values below this is treated as noise.
CHEMICAL_NOISE_FLOOR = 1.0

# Persistence protection threshold for Stage 2 — clusters at or above this
# max persistence are unconditionally excluded from removal in the σ analysis.
PERSISTENCE_PROTECTION_THRESHOLD = 0.9

# Hard topological veto — pairs more than this many bonds apart are never
# merged regardless of what other metrics say.
TOPOLOGICAL_MERGE_VETO = 6


# ═══════════════════════════════════════════════════════════════════════════════
#   CORRECTION AUDIT TRAIL
# ═══════════════════════════════════════════════════════════════════════════════

class CorrectionAction:
    """
    Records a single automated correction applied during second-round clustering.
    Travels upstream with the ClusterCollection so the caller can log or inspect it.

    Attributes
    ----------
    action_type : str
        One of 'MERGE', 'REMOVE', or 'FLAGGED_FOR_REVIEW'.
    clusters_involved : list[int]
        IDs of the clusters affected by this action.
    reason : str
        Human-readable explanation of why the action was taken.
    confidence : float
        Proxy for how strongly the evidence supports the action.
    """

    def __init__(self, action_type, clusters_involved, reason, confidence=1.0):
        self.action_type       = action_type
        self.clusters_involved = clusters_involved
        self.reason            = reason
        self.confidence        = confidence

    def __repr__(self):
        return (f"CorrectionAction({self.action_type}, "
                f"clusters={self.clusters_involved}, "
                f"confidence={self.confidence:.2f})")

    def to_dict(self):
        return {
            "action_type":       self.action_type,
            "clusters_involved": self.clusters_involved,
            "reason":            self.reason,
            "confidence":        self.confidence,
        }


class CorrectionReport:
    """
    Full audit trail of all automated corrections applied to one molecule's
    clustering. Intended to travel upstream so downstream users can filter
    molecules that required correction and inspect them manually.
    """

    def __init__(self, original_cluster_count=0):
        self.was_triggered          = False
        self.actions                = []
        self.original_cluster_count = original_cluster_count
        self.final_cluster_count    = original_cluster_count

    def add(self, action):
        self.actions.append(action)
        self.was_triggered = True

    def to_dict(self):
        return {
            "was_triggered":          self.was_triggered,
            "original_cluster_count": self.original_cluster_count,
            "final_cluster_count":    self.final_cluster_count,
            "actions":                [a.to_dict() for a in self.actions],
        }

    def __repr__(self):
        return (f"CorrectionReport(triggered={self.was_triggered}, "
                f"actions={len(self.actions)}, "
                f"{self.original_cluster_count}→{self.final_cluster_count} clusters)")


# ═══════════════════════════════════════════════════════════════════════════════
#   CLUSTER
# ═══════════════════════════════════════════════════════════════════════════════

class Cluster:
    """
    A group of external atoms identified as forming one molecular corner.
    Atoms are stored as direct references to Atom3D objects.
    """

    def __init__(self, cluster_id, atoms):
        self.id               = cluster_id
        self.atoms            = list(atoms)
        self.correction_flag  = None
        self._centre           = None
        self._mean_persistence = None
        self._max_persistence  = None
        self._suspicion_score  = None
        self.recompute()

    def recompute(self):
        """
        Recomputes geometric centre, mean and max persistence from current
        atom list. Must be called after atoms are added or removed.
        """
        if not self.atoms:
            self._centre           = None
            self._mean_persistence = None
            self._max_persistence  = None
            return

        positions = np.array([a.get_position() for a in self.atoms])
        self._centre = positions.mean(axis=0)

        scores = []
        for a in self.atoms:
            p = a.get_persistence()
            if p is not None:
                scores.append(p.score)
            elif a.radial_excess is not None:
                scores.append(max(0.0, a.radial_excess))
            else:
                d = a.get_distance_to_ellipsoid()
                scores.append(d if d is not None else 0.0)

        self._mean_persistence = float(np.mean(scores)) if scores else 0.0
        self._max_persistence  = float(np.max(scores))  if scores else 0.0

    @property
    def centre(self):
        return self._centre

    @property
    def mean_persistence(self):
        return self._mean_persistence

    @property
    def n_atoms(self):
        return len(self.atoms)

    @property
    def suspicion_score(self):
        return self._suspicion_score

    @property
    def max_persistence(self):
        return self._max_persistence

    def merge_with(self, other, new_id=None):
        """
        Absorbs all atoms from another cluster into this one.
        Updates cluster label on each absorbed atom and recomputes geometry.
        """
        for atom in other.atoms:
            atom.set_cluster_label(self.id)
            self.atoms.append(atom)
        other.atoms = []
        other.correction_flag = "removed_by_merge"
        if new_id is not None:
            self.id = new_id
        self.recompute()

    def absorb_intermediate_atoms(self, atoms):
        """
        Absorbs a list of intermediate atoms (from noise or internal pool)
        into this cluster. Updates their cluster label. Classification is
        preserved to maintain audit trail of where the atom came from.
        """
        for atom in atoms:
            atom.set_cluster_label(self.id)
            self.atoms.append(atom)
        self.recompute()

    # def absorb_noise_atoms(self, noise_atoms):
    #     """ Absorbs a list of noise atoms into this cluster. """
    #     for atom in noise_atoms:
    #         atom.set_cluster_label(self.id)
    #         self.atoms.append(atom)
    #     self.recompute()

    def local_indices(self):
        """ Returns the set of local atom indices for BFS lookup. """
        return {a.get_local_index() for a in self.atoms}

    def __repr__(self):
        return (f"Cluster(id={self.id}, n_atoms={self.n_atoms}, "
                f"persistence={self._mean_persistence:.3f})")


# ═══════════════════════════════════════════════════════════════════════════════
#   CLUSTER COLLECTION
# ═══════════════════════════════════════════════════════════════════════════════

class ClusterCollection:
    """
    Orchestrates external-atom clustering and second-round correction
    for a single molecule.

    Public entry point
    ------------------
    ClusterCollection.build(molecule, ellipsoid, strategy, **kwargs)

    After build(), call:
        collection.run_correction()     — applies both correction stages
        collection.sync_atom_labels()   — pushes corrected labels back to atoms
        collection.report               — CorrectionReport for upstream logging
    """

    # ── Construction ──────────────────────────────────────────────────────────

    def __init__(self, molecule, ellipsoid):
        self._molecule    = molecule
        self._ellipsoid   = ellipsoid
        self._clusters    = {}
        self._noise_atoms = []
        self._adjacency   = defaultdict(set)
        self.report       = None

        # Debug reporting parameters (set by build() or externally)
        self._report_mode                     = "full"
        self._clustering_strategy             = None
        self._clustering_params               = None
        self._clustering_defaults_applied     = {}

    # @classmethod
    # def build(cls, molecule, ellipsoid, strategy="euclidean", **kwargs):
    #     """
    #     Factory. Runs clustering strategy on external atoms and builds
    #     the collection.
    #     """
    #     collection = cls(molecule, ellipsoid)

    #     for i, j in molecule.get_relevant_bond_indices():
    #         collection._adjacency[i].add(j)
    #         collection._adjacency[j].add(i)

    #     if strategy == "euclidean":
    #         labels, atoms = collection._cluster_euclidean(**kwargs)
    #     elif strategy == "spherical":
    #         labels, atoms = collection._cluster_spherical(**kwargs)
    #     else:
    #         raise ValueError(f"Unknown clustering strategy: {strategy}")

    #     clustered = defaultdict(list)
    #     for atom, label in zip(atoms, labels):
    #         if label == -1:
    #             collection._noise_atoms.append(atom)
    #         else:
    #             clustered[label].append(atom)

    #     collection._clusters = {
    #         label: Cluster(cluster_id=label, atoms=atom_list)
    #         for label, atom_list in clustered.items()
    #     }
    #     collection.report = CorrectionReport(
    #         original_cluster_count=len(collection._clusters)
    #     )
    #     return collection

    @classmethod
    def build(cls, molecule, ellipsoid, strategy="euclidean", report_mode="full", **kwargs):
        """
        Factory. Runs clustering strategy on external atoms and builds the collection.

        For euclidean clustering, if 'eps' is not provided (or is None),
        a default is computed from the molecule's radius:
            eps = clip(molecular_radius / 3, 2.0, 3.5)
        """
        collection = cls(molecule, ellipsoid)

        collection._report_mode = report_mode       # TODO: Make it into the constructor through kwargs

        for i, j in molecule.get_relevant_bond_indices():
            collection._adjacency[i].add(j)
            collection._adjacency[j].add(i)

        # Capture user-provided keys BEFORE resolving defaults
        original_keys = set(kwargs.keys())
        kwargs        = cls._resolve_default_params(molecule, strategy, kwargs)

        # Track resolved parameters and which came from defaults
        collection._clustering_strategy         = strategy
        collection._clustering_params           = dict(kwargs)
        collection._clustering_defaults_applied = {
            k: v for k, v in kwargs.items() if k not in original_keys
        }

        if strategy == "euclidean":
            labels, atoms = collection._cluster_euclidean(**kwargs)
        elif strategy == "spherical":
            labels, atoms = collection._cluster_spherical(**kwargs)
        else:
            raise ValueError(f"Unknown clustering strategy: {strategy}")

        clustered = defaultdict(list)
        for atom, label in zip(atoms, labels):
            if label == -1:
                collection._noise_atoms.append(atom)
            else:
                clustered[label].append(atom)

        collection._clusters = {
            label: Cluster(cluster_id=label, atoms=atom_list)
            for label, atom_list in clustered.items()
        }
        collection.report = CorrectionReport(
            original_cluster_count=len(collection._clusters)
        )
        return collection


    @staticmethod
    def _resolve_default_params(molecule, strategy, params):
        """
        Fills in default clustering parameters where not explicitly provided.

        For euclidean clustering:
            eps         → clip(molecular_radius / 3, 2.0, 3.5) if not set
            min_samples → 1 if not set

        For spherical clustering:
            eps_angle   → 0.20 if not set
            min_samples → 1 if not set
        """
        params = dict(params)   # avoid mutating caller's dict

        if strategy == "euclidean":
            if params.get("eps") is None:
                R = molecule.get_molecular_radius()
                params["eps"] = float(np.clip(R / 3, 2.0, 3.5))
            params.setdefault("min_samples", 1)

        elif strategy == "spherical":
            params.setdefault("eps_angle", 0.20)
            params.setdefault("min_samples", 1)

        return params

    # ── Clustering strategies (private) ───────────────────────────────────────

    def _cluster_euclidean(self, eps=2.0, min_samples=1):
        external_atoms = self._molecule.get_external_atoms()
        if not external_atoms:
            return [], []
        coords = np.array([a.get_position() for a in external_atoms])
        labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(coords)
        for atom, label in zip(external_atoms, labels):
            atom.set_cluster_label(label)
        return list(labels), external_atoms

    def _cluster_spherical(self, eps_angle=0.20, min_samples=1,
                           use_ellipsoid_frame=True, excess_quantile=None):
        external_atoms = self._molecule.get_external_atoms()
        if not external_atoms:
            return [], []
        directions, selected = [], []
        for atom in external_atoms:
            u = self._molecule.get_atom_unit_direction(
                atom, ellipsoid=self._ellipsoid,
                use_ellipsoid_frame=use_ellipsoid_frame
            )
            if u is None:
                continue
            directions.append(u)
            selected.append(atom)
        if not directions:
            return [], []
        X    = np.asarray(directions)
        dots = np.clip(X @ X.T, -1.0, 1.0)
        D    = np.arccos(dots)
        labels = DBSCAN(
            eps=eps_angle, min_samples=min_samples, metric="precomputed"
        ).fit_predict(D)
        for atom, label in zip(selected, labels):
            atom.set_cluster_label(label)
        return list(labels), selected

    # ── Accessors ─────────────────────────────────────────────────────────────

    def get_clusters(self):
        return [c for c in self._clusters.values() if c.n_atoms > 0]

    def get_cluster(self, cluster_id):
        return self._clusters.get(cluster_id)

    def n_clusters(self):
        return len(self.get_clusters())

    # ═══════════════════════════════════════════════════════════════════════════
    #   TOP-LEVEL ORCHESTRATOR
    # ═══════════════════════════════════════════════════════════════════════════

    def run_correction(self, apply_advanced=True, max_iterations=5, dominance_tolerance=0.8,
                    benefit_threshold=0.2, bfs_hop_limit=10):
        """
        Full correction pipeline in two stages.

        Stage 1 — split_correction() — coherent gap analysis on individual
                per-cluster metrics (nearest-neighbour distance, atom count)
                with mutual-selection validation and topological veto.

        Stage 2 — weak_cluster_correction() — dominance-based hard cutoff.
                Non-dominant clusters are either absorbed or removed.

        Parameters
        ----------
        max_iterations : int
            Safety cap on Stage 1 recursion. Default 5.
        dominance_tolerance : float in (0, 1]
            Fraction of P_max required to be considered dominant. Default 0.8.
        benefit_threshold : float
            Minimum transfer benefit for merge decisions. Default 0.2.
        bfs_hop_limit : int
            BFS depth limit. Default 10.
        """
        if apply_advanced:
            self.split_correction(
                max_iterations=max_iterations,
                bfs_hop_limit=bfs_hop_limit
            )
            self.weak_cluster_correction(
                dominance_tolerance=dominance_tolerance,
                benefit_threshold=benefit_threshold,
                bfs_hop_limit=bfs_hop_limit
            )
        self.report.final_cluster_count = self.n_clusters()

    # ═══════════════════════════════════════════════════════════════════════════
    #   STAGE 1 — SPLIT CORRECTION (COHERENT SORTED-GAP ANALYSIS)
    # ═══════════════════════════════════════════════════════════════════════════

    def split_correction(self, max_iterations=5, bfs_hop_limit=10):
        """
        Iteratively detects and merges spuriously split clusters via coherent
        sorted-gap analysis on three independent metrics:

            (1) pairwise Euclidean distances D_ij
            (2) sum of atom counts n_i + n_j
            (3) BFS topological distances T_ij (bond hops)

        A pair is a merge candidate if it falls below the primary sorted-gap
        in ALL three metrics. Requiring coherence across independent signals
        prevents false positives from any single metric.

        A hard topological veto rejects pairs with T_ij > TOPOLOGICAL_MERGE_VETO
        regardless of other agreement.

        Iterates until no more coherent gaps exist (post-merge the distribution
        "regularises" and coherent structure disappears) or max_iterations is
        reached.

        Parameters
        ----------
        max_iterations : int
            Safety cap on recursion depth. Default 5.
        bfs_hop_limit : int
            BFS depth limit for noise atom absorption during merges.
        """
        for iteration in range(max_iterations):
            clusters = self.get_clusters()
            if len(clusters) < 3:
                # Need at least 3 clusters for a meaningful gap analysis
                return

            merge_pairs = self._find_coherent_split_pairs(clusters)

            if not merge_pairs:
                return  # convergence — no more coherent structure

            # Execute merges — each pair may involve clusters already consumed
            # by an earlier merge in this iteration, so we track live cluster IDs
            merged_ids = set()
            for ci, ci_metrics in merge_pairs:
                cj, D_ij, n_sum, T_ij = ci_metrics
                if ci.id in merged_ids or cj.id in merged_ids:
                    continue
                if ci.n_atoms == 0 or cj.n_atoms == 0:
                    continue

                # Merge donor into the larger cluster (anchor)
                anchor, donor = (ci, cj) if ci.n_atoms >= cj.n_atoms else (cj, ci)
                noise_between = self._noise_atoms_between(anchor, donor)
                donor_id      = donor.id
                anchor.merge_with(donor)
                if noise_between:
                    anchor.absorb_intermediate_atoms(noise_between)
                    for a in noise_between:
                        self._noise_atoms.remove(a)
                del self._clusters[donor_id]
                merged_ids.update([anchor.id, donor_id])

                self.report.add(CorrectionAction(
                    action_type       = "MERGE",
                    clusters_involved = [anchor.id, donor_id],
                    reason            = (f"Split detected (iteration {iteration+1}): "
                                         f"coherent gap in D={D_ij:.2f}, "
                                         f"n_sum={n_sum}, T={T_ij}. "
                                         f"Merged into C{anchor.id}."),
                    confidence        = 0.9
                ))

    def _find_coherent_split_pairs(self, clusters):
        """
        Identifies split pairs via per-cluster coherent gap analysis on TWO
        independent individual metrics:

            (1) d_k^min — nearest-neighbour distance for each cluster
            (2) n_k     — atom count for each cluster

        A cluster is a "candidate donor" if it falls below the primary sorted-gap
        in BOTH metrics — i.e. it has an anomalously close neighbour AND an
        anomalously low atom count. This directly captures the split signature.

        A pair (i, j) is a merge candidate only if:
            - both i and j are candidate donors (mutual selection — prevents
            one hub cluster absorbing everything)
            - j is i's nearest neighbour AND i is j's nearest neighbour
            - topological distance T_ij <= TOPOLOGICAL_MERGE_VETO

        Returns list of (Cluster, (Cluster, D_ij, n_sum, T_ij)) tuples,
        sorted by D_ij ascending (closest pairs merged first).
        """
        n = len(clusters)
        if n < 3:
            return []

        # ── Per-cluster nearest-neighbour distance and nearest neighbour id ──
        centres = np.array([c.centre for c in clusters])
        diff    = centres[:, None, :] - centres[None, :, :]
        D_full  = np.sqrt((diff ** 2).sum(axis=-1))
        np.fill_diagonal(D_full, np.inf)

        nn_distance = D_full.min(axis=1)
        nn_index    = D_full.argmin(axis=1)
        id_to_idx   = {c.id: k for k, c in enumerate(clusters)}
        nn_id_map   = {clusters[k].id: clusters[nn_index[k]].id
                    for k in range(n)}

        # ── Sorted-gap analysis on nearest-neighbour distances ───────────────
        close_ids = self._values_below_primary_gap(
            {clusters[k].id: nn_distance[k] for k in range(n)}
        )

        # ── Sorted-gap analysis on atom counts ───────────────────────────────
        small_ids = self._values_below_primary_gap(
            {c.id: float(c.n_atoms) for c in clusters}
        )

        # ── Candidate donors: below primary gap in BOTH metrics ──────────────
        candidate_donor_ids = close_ids & small_ids
        if len(candidate_donor_ids) < 2:
            return []

        # ── Build merge pairs: mutual nearest neighbours, both candidates ────
        merge_pairs = []
        processed   = set()

        for donor_id in candidate_donor_ids:
            if donor_id in processed:
                continue
            partner_id = nn_id_map[donor_id]

            # Partner must also be a candidate donor (mutual selection)
            if partner_id not in candidate_donor_ids:
                continue

            # Mutual nearest neighbour check
            if nn_id_map[partner_id] != donor_id:
                continue

            # Retrieve cluster objects and validate topology
            ci = clusters[id_to_idx[donor_id]]
            cj = clusters[id_to_idx[partner_id]]
            T_ij = self._bfs_distance(ci, cj,
                                    hop_limit=TOPOLOGICAL_MERGE_VETO + 2)
            if T_ij > TOPOLOGICAL_MERGE_VETO:
                continue

            D_ij  = float(D_full[id_to_idx[donor_id], id_to_idx[partner_id]])
            n_sum = ci.n_atoms + cj.n_atoms
            merge_pairs.append((ci, (cj, D_ij, n_sum, T_ij)))
            processed.update([donor_id, partner_id])

        merge_pairs.sort(key=lambda x: x[1][1])   # sort by D_ij ascending
        return merge_pairs

    def _pairs_below_primary_gap(self, eligible_pairs, metric_key,
                                 smaller_is_split=True):
        """
        Identifies which pairs fall below the primary sorted-gap in the given
        metric. Returns a set of pair keys.

        Uses normalised sorted-gap analysis:
            g_k = (v_{k+1} - v_k) / max(v_{k+1}, CHEMICAL_NOISE_FLOOR)

        Values below CHEMICAL_NOISE_FLOOR (1.0 Å) collapse gaps to zero,
        eliminating spurious separations in chemically-meaningless regimes.

        The primary gap is the largest g_k across all sorted values.
        Pairs at positions <= gap position (when smaller_is_split=True) are
        returned.
        """
        if len(eligible_pairs) < 2:
            return set()

        # Sort pairs by the chosen metric ascending
        sorted_items = sorted(eligible_pairs.items(),
                              key=lambda x: x[1][metric_key])
        values = np.array([item[1][metric_key] for item in sorted_items],
                          dtype=float)

        # Compute normalised gaps
        gaps = np.zeros(len(values) - 1)
        for k in range(len(values) - 1):
            v_next = max(values[k + 1], CHEMICAL_NOISE_FLOOR)
            gap    = values[k + 1] - values[k]
            gaps[k] = gap / v_next if v_next > 0 else 0.0

        # Zero out gaps in the chemical noise floor regime
        for k in range(len(values) - 1):
            if values[k + 1] < CHEMICAL_NOISE_FLOOR:
                gaps[k] = 0.0

        if gaps.max() <= 0:
            return set()

        # Primary gap position — the split point in this metric
        primary_gap_idx = int(np.argmax(gaps))

        # Return pairs at positions <= primary_gap_idx (below the gap)
        if smaller_is_split:
            below_keys = {sorted_items[k][0]
                          for k in range(primary_gap_idx + 1)}
        else:
            below_keys = {sorted_items[k][0]
                          for k in range(primary_gap_idx + 1, len(sorted_items))}
        return below_keys
    
    def _values_below_primary_gap(self, values_dict):
        """
        Individual per-cluster analogue of _pairs_below_primary_gap.

        Given a dict {cluster_id: value}, sorts values ascending, computes
        normalised sorted gaps, and returns the set of cluster IDs whose
        values fall at or below the primary (largest) gap position.

        Uses the same normalisation:
            g_k = (v_{k+1} - v_k) / max(v_{k+1}, CHEMICAL_NOISE_FLOOR)

        Values below CHEMICAL_NOISE_FLOOR collapse gaps to zero — protects
        against spurious separations in chemically-meaningless regimes.
        """
        if len(values_dict) < 2:
            return set()

        sorted_items = sorted(values_dict.items(), key=lambda x: x[1])
        values       = np.array([v for _, v in sorted_items], dtype=float)

        gaps = np.zeros(len(values) - 1)
        for k in range(len(values) - 1):
            v_next  = max(values[k + 1], CHEMICAL_NOISE_FLOOR)
            gap     = values[k + 1] - values[k]
            gaps[k] = gap / v_next if v_next > 0 else 0.0
        for k in range(len(values) - 1):
            if values[k + 1] < CHEMICAL_NOISE_FLOOR:
                gaps[k] = 0.0

        if gaps.max() <= 0:
            return set()

        primary_gap_idx = int(np.argmax(gaps))
        below_ids = {sorted_items[k][0] for k in range(primary_gap_idx + 1)}
        return below_ids

    # ═══════════════════════════════════════════════════════════════════════════
    #   STAGE 2 — WEAK CLUSTER CORRECTION (SIGMA GAP + TRANSFER BENEFIT)
    # ═══════════════════════════════════════════════════════════════════════════

    def weak_cluster_correction(self, dominance_tolerance=0.8,
                                benefit_threshold=0.2, bfs_hop_limit=10):
        """
        Stage 2 correction — enforces the hard rule that no low-persistence
        cluster survives alone in the analysis.

        Algorithm
        ---------
        Dominant clusters are those with max_persistence >= dominance_tolerance
        * P_max, where P_max is the highest max_persistence across all clusters.
        All other clusters are 'weak' and must either be absorbed by a dominant
        receiver or removed.

        Weak clusters are processed in ascending max_persistence order (weakest
        first). For each, the transfer benefit B(j→i) is computed against all
        remaining dominant clusters, and the weak cluster is either merged into
        the best receiver (if B > threshold) or removed.

        Parameters
        ----------
        dominance_tolerance : float in (0, 1]
            Fraction of P_max a cluster must reach to be considered dominant.
            Default 0.8 — allows slightly more interior clusters to survive.
        benefit_threshold : float
            Minimum transfer benefit for merging into a receiver. Default 0.2.
        bfs_hop_limit : int
            BFS depth limit for noise atom absorption. Default 10.
        """
        clusters = self.get_clusters()
        if len(clusters) < 2:
            return

        # ── Determine dominance ──────────────────────────────────────────────
        p_values = [c.max_persistence if c.max_persistence is not None else 0.0
                    for c in clusters]
        p_max    = max(p_values) if p_values else 0.0
        if p_max <= 0:
            return   # no meaningful persistence signal — cannot classify

        dominance_floor = dominance_tolerance * p_max

        dominant_ids = {
            c.id for c in clusters
            if (c.max_persistence is not None
                and c.max_persistence >= dominance_floor)
        }
        weak_clusters = [c for c in clusters if c.id not in dominant_ids]

        if not weak_clusters:
            return   # all clusters are dominant, nothing to do

        # ── Process weak clusters ascending by persistence (weakest first) ───
        # After each action, receiver n_i updates automatically via recompute(),
        # so B(j→i) reflects the current state on every iteration.
        weak_sorted = sorted(
            weak_clusters,
            key=lambda c: c.max_persistence if c.max_persistence is not None else 0.0
        )

        for weak in weak_sorted:
            if weak.n_atoms == 0:
                continue   # already consumed by a prior merge

            # Receivers are only the still-active dominant clusters
            receivers = [c for c in self.get_clusters()
                        if c.id in dominant_ids and c.n_atoms > 0]

            self._decide(weak, receivers, benefit_threshold, bfs_hop_limit)


    def _atom_persistence(self, atom):
        """ Best-available persistence score for a single atom. """
        p = atom.get_persistence()
        if p is not None:
            return p.score
        if atom.radial_excess is not None:
            return max(0.0, atom.radial_excess)
        d = atom.get_distance_to_ellipsoid()
        return d if d is not None else 0.0


    def _transfer_benefit(self, weak, receiver, d_tilde):
        """ B(j→i) = P_i * (1 - n_i / Ñ) * exp(-D_ij / d̃) """
        all_clusters = self.get_clusters()
        n_tilde      = np.median([c.n_atoms for c in all_clusters])
        if n_tilde == 0:
            return 0.0
        pi   = receiver.max_persistence if receiver.max_persistence is not None else 0.0
        ni   = receiver.n_atoms
        d_ij = np.linalg.norm(weak.centre - receiver.centre)
        return pi * (1.0 - ni / n_tilde) * np.exp(-d_ij / d_tilde)

    
    def _decide(self, weak, receivers, benefit_threshold, bfs_hop_limit):
        """ Merge weak into best receiver if B > threshold, else remove. """
        if not receivers:
            self._remove_cluster(weak, reason="No valid receivers available.")
            return

        all_clusters = self.get_clusters()
        centres      = np.array([c.centre for c in all_clusters if c.n_atoms > 0])
        if len(centres) >= 2:
            diff    = centres[:, None, :] - centres[None, :, :]
            D_all   = np.sqrt((diff ** 2).sum(axis=-1))
            np.fill_diagonal(D_all, np.inf)
            d_tilde = float(np.median(D_all[D_all < np.inf]))
        else:
            d_tilde = 1.0

        best_receiver, best_benefit = None, -np.inf
        for r in receivers:
            b = self._transfer_benefit(weak, r, d_tilde)
            if b > best_benefit:
                best_benefit, best_receiver = b, r

        if best_benefit > benefit_threshold:
            noise_between = self._noise_atoms_between(weak, best_receiver)
            weak_id       = weak.id
            best_receiver.merge_with(weak)
            if noise_between:
                best_receiver.absorb_intermediate_atoms(noise_between)
                for a in noise_between:
                    if a in self._noise_atoms:
                        self._noise_atoms.remove(a)
            del self._clusters[weak_id]
            self.report.add(CorrectionAction(
                action_type       = "MERGE",
                clusters_involved = [weak_id, best_receiver.id],
                reason            = (f"Weak cluster (P={weak.max_persistence:.3f}) "
                                    f"merged into C{best_receiver.id} "
                                    f"(B={best_benefit:.3f})"),
                confidence        = best_benefit
            ))
        else:
            self._remove_cluster(
                weak,
                reason=(f"Weak cluster (P={weak.max_persistence:.3f}), "
                        f"best B={best_benefit:.3f} below threshold. Removed.")
            )

    def _remove_cluster(self, cluster, reason=""):
        cluster.correction_flag = "removed"
        for atom in cluster.atoms:
            atom.set_cluster_label(-1)
            self._noise_atoms.append(atom)
        cluster_id    = cluster.id
        cluster.atoms = []
        del self._clusters[cluster_id]
        self.report.add(CorrectionAction(
            action_type       = "REMOVE",
            clusters_involved = [cluster_id],
            reason            = reason,
            confidence        = 0.8
        ))

    # ── Utility ───────────────────────────────────────────────────────────────

    def _bfs_traverse(self, sources, hop_limit):
        """
        Single-source (or multi-source) BFS on the relevant-bond graph.
        Returns dict {local_index: hop_count} for all nodes reachable
        from `sources` within hop_limit bonds.

        Shared primitive used by _bfs_distance and _noise_atoms_between.
        """
        distances = {idx: 0 for idx in sources}
        queue     = deque((idx, 0) for idx in sources)
        while queue:
            current, hops = queue.popleft()
            if hops >= hop_limit:
                continue
            for nb in self._adjacency[current]:
                if nb not in distances:
                    distances[nb] = hops + 1
                    queue.append((nb, hops + 1))
        return distances


    def _bfs_distance(self, cluster_i, cluster_j, hop_limit=10):
        """
        Minimum number of bonds between any atom in cluster_i and any atom
        in cluster_j. Returns hop_limit + 1 if not reached within the limit.
        """
        distances = self._bfs_traverse(cluster_i.local_indices(), hop_limit)
        targets   = cluster_j.local_indices()
        reached   = [distances[idx] for idx in targets if idx in distances]
        return min(reached) if reached else hop_limit + 1


    def _noise_atoms_between(self, cluster_i, cluster_j, path_hop_limit=None):
        """
        Atoms lying on any path from cluster_i to cluster_j of length
        <= path_hop_limit bonds, drawn from BOTH the noise pool AND the
        internal atom pool.

        Internal atoms are the actual cause of most spurious splits — they
        sit between what should be one corner and break spatial continuity.
        Absorbing them restores the corner's completeness.

        Uses the intersection of two BFS traversals from each cluster boundary
        at half budget, so any atom in the intersection lies on some path of
        total length at most path_hop_limit.

        Classification of absorbed atoms is preserved (internal atoms remain
        flagged as 'internal') to maintain an audit trail of where each atom
        in the merged cluster originated.
        """
        if path_hop_limit is None:
            path_hop_limit = TOPOLOGICAL_MERGE_VETO
        half = max(1, path_hop_limit // 2)

        from_i = self._bfs_traverse(cluster_i.local_indices(), half)
        from_j = self._bfs_traverse(cluster_j.local_indices(), half)

        # Candidate atoms — both DBSCAN noise atoms and internal atoms.
        # Internal atoms are typically the cause of spurious splits and need
        # to be absorbed to restore corner completeness.
        candidate_atoms = list(self._noise_atoms) + [
            a for a in self._molecule.get_relevant_atoms()
            if a.get_classification() == "internal"
        ]
        candidate_idx = {a.get_local_index(): a for a in candidate_atoms}

        between = (from_i.keys() & from_j.keys()) & candidate_idx.keys()
        return [candidate_idx[idx] for idx in between]


    def sync_atom_labels(self):
        """ Pushes cluster labels back to atoms after correction. """
        for cluster in self.get_clusters():
            for atom in cluster.atoms:
                atom.set_cluster_label(cluster.id)
        for atom in self._noise_atoms:
            atom.set_cluster_label(-1)

    # ═══════════════════════════════════════════════════════════════════════════
    #   DEBUG
    # ═══════════════════════════════════════════════════════════════════════════

    def debug_correction(self, max_iterations=5, dominance_tolerance=0.8,
                        benefit_threshold=0.2, bfs_hop_limit=10,
                        report_mode=None):
        """
        Prints a full diagnostic trace of what run_correction() would do,
        without applying any changes.

        Parameters
        ----------
        report_mode : {'full', 'compact', 'none'} or None
            Controls verbosity. If None, uses self._report_mode set by build().
            'none'    → prints nothing.
            'compact' → prints only the molecule header and final cluster count.
            'full'    → prints the complete diagnostic trace.
        """
        mode = self._report_mode

        print(f"[DEBUG] debug_correction() effective mode = {mode!r} "
          f"(param={report_mode!r}, stored={self._report_mode!r})")

        if mode == "none":
            return

        # Molecule header — visible marker for start of a molecule's report
        mol_name = getattr(self._molecule, "get_name", lambda: "unknown")()
        print("\n" + "=" * 60)
        print(f"====   MOLECULE: {mol_name}")
        print("=" * 60)

        if mode == "compact":
            n = self.n_clusters()
            print(f"  Clusters detected: {n}")
            if self._clustering_params:
                print(f"  Clustering: {self._clustering_strategy} "
                    f"with {self._clustering_params}")
            return
        clusters = self.get_clusters()
        n        = len(clusters)

        print("\n" + "═" * 60)
        print(f"  CLUSTER COLLECTION DEBUG (v2)  —  {n} clusters")
        print("═" * 60)

        if n < 2:
            print("  Less than 2 clusters — nothing to correct.")
            return

        # ── Cluster summary ───────────────────────────────────────────────
        print("\n── Cluster summary ──────────────────────────────────────────")
        print(f"  {'ID':>4}  {'n_atoms':>7}  {'max_pers':>9}  {'mean_pers':>10}  "
              f"{'centre':<32}  persistence signature")
        for c in clusters:
            scores    = [self._atom_persistence(a) for a in c.atoms]
            signature = sorted(scores, reverse=True)
            sig_str   = "[" + ", ".join(f"{v:.3f}" for v in signature) + "]"
            print(f"  {c.id:>4}  {c.n_atoms:>7}  "
                  f"{c.max_persistence:>9.4f}  "
                  f"{c.mean_persistence:>10.4f}  "
                  f"{np.array2string(c.centre, precision=2, suppress_small=True):<32}  "
                  f"{sig_str}")
            
        # ── Clustering parameters used ────────────────────────────────────────
        print("\n── Clustering parameters ────────────────────────────────────")
        print(f"  strategy: {self._clustering_strategy}")

        # Show molecular radius if any parameter was auto-computed
        if self._clustering_defaults_applied and self._clustering_strategy == "euclidean":
            R = self._molecule.get_molecular_radius()
            print(f"  molecular radius: {R:.3f} Å  "
                f"(default eps = clip(R/3, 2.0, 3.5) = "
                f"{float(np.clip(R/3, 2.0, 3.5)):.3f})")

        print(f"  strategy: {self._clustering_strategy}")
        for key, value in self._clustering_params.items():
            if key in self._clustering_defaults_applied:
                print(f"  {key} = {value}  ← default (auto-computed)")
            else:
                print(f"  {key} = {value}  (user-provided)")

        # ── Distance matrix ────────────────────────────────────────────────
        print("\n── Inter-cluster distance matrix ────────────────────────────")
        centres = np.array([c.centre for c in clusters])
        diff    = centres[:, None, :] - centres[None, :, :]
        D       = np.sqrt((diff ** 2).sum(axis=-1))
        np.fill_diagonal(D, np.inf)
        ids = [c.id for c in clusters]
        print("        " + "".join(f"  C{cid:>3}" for cid in ids))
        for i, ci in enumerate(clusters):
            row = f"  C{ci.id:>3}  "
            for j in range(n):
                val = D[i, j]
                row += f"  {val:>5.2f}" if not np.isinf(val) else "    inf"
            print(row)

        # ── Stage 1: coherent per-cluster gap analysis ────────────────────
        print("\n── Stage 1: coherent per-cluster gap analysis ───────────────")
        if n < 3:
            print("  Fewer than 3 clusters — Stage 1 requires at least 3.")
        else:
            # Per-cluster metrics
            centres_arr = np.array([c.centre for c in clusters])
            diff_arr    = centres_arr[:, None, :] - centres_arr[None, :, :]
            D_arr       = np.sqrt((diff_arr ** 2).sum(axis=-1))
            np.fill_diagonal(D_arr, np.inf)
            nn_dist     = D_arr.min(axis=1)
            nn_idx      = D_arr.argmin(axis=1)

            nn_distance_map = {clusters[k].id: nn_dist[k] for k in range(n)}
            atom_count_map  = {c.id: float(c.n_atoms) for c in clusters}
            nn_partner_map  = {clusters[k].id: clusters[nn_idx[k]].id
                            for k in range(n)}

            # Print sorted values for each metric with gap markers
            for label, values_map in [("Nearest-neighbour distance d_k^min",
                                        nn_distance_map),
                                    ("Atom count n_k",
                                        atom_count_map)]:
                print(f"\n  ── {label} ── sorted ascending ──")
                sorted_items = sorted(values_map.items(), key=lambda x: x[1])
                values       = np.array([v for _, v in sorted_items],
                                        dtype=float)
                gaps = np.zeros(len(values) - 1)
                for k in range(len(values) - 1):
                    v_next  = max(values[k + 1], CHEMICAL_NOISE_FLOOR)
                    gap     = values[k + 1] - values[k]
                    gaps[k] = gap / v_next if v_next > 0 else 0.0
                for k in range(len(values) - 1):
                    if values[k + 1] < CHEMICAL_NOISE_FLOOR:
                        gaps[k] = 0.0
                primary = int(np.argmax(gaps)) if gaps.max() > 0 else -1
                for k, (cid, v) in enumerate(sorted_items):
                    marker = ""
                    if k <= primary:
                        marker += "  ← below primary gap"
                    if k == primary:
                        marker += "  *** PRIMARY GAP ***"
                    gap_str = f"gap={gaps[k]:>6.3f}" if k < len(gaps) else "(last)"
                    print(f"    C{cid:>3}  v={v:>7.3f}  {gap_str}{marker}")

            close_ids = self._values_below_primary_gap(nn_distance_map)
            small_ids = self._values_below_primary_gap(atom_count_map)
            candidate_donors = close_ids & small_ids

            print(f"\n  Close (below NN dist gap)  : {sorted(close_ids)}")
            print(f"  Small (below atom count gap): {sorted(small_ids)}")
            print(f"\n  *** CANDIDATE DONORS (both): {sorted(candidate_donors)} ***")

            # Mutual nearest neighbour check + topology
            print(f"\n  Mutual nearest neighbour check + topology veto "
                f"(T <= {TOPOLOGICAL_MERGE_VETO}):")
            id_to_idx = {c.id: k for k, c in enumerate(clusters)}
            processed = set()
            for donor_id in sorted(candidate_donors):
                if donor_id in processed:
                    continue
                partner_id = nn_partner_map[donor_id]
                reasons = []
                if partner_id not in candidate_donors:
                    reasons.append("partner not a candidate donor")
                if nn_partner_map.get(partner_id) != donor_id:
                    reasons.append("not mutual NN")
                ci = clusters[id_to_idx[donor_id]]
                cj = clusters[id_to_idx[partner_id]]
                T_ij = self._bfs_distance(ci, cj,
                                        hop_limit=TOPOLOGICAL_MERGE_VETO + 2)
                if T_ij > TOPOLOGICAL_MERGE_VETO:
                    reasons.append(f"topological veto (T={T_ij})")
                if not reasons:
                    print(f"    (C{donor_id}, C{partner_id}) → MERGE  "
                        f"(T={T_ij})")
                    processed.update([donor_id, partner_id])
                else:
                    print(f"    (C{donor_id}, C{partner_id}) → skip  "
                        f"({'; '.join(reasons)})")

        # ── Stage 2: dominance-based weak cluster detection ───────────────
        print("\n── Stage 2: dominance-based weak cluster detection ──────────")

        p_values = [c.max_persistence if c.max_persistence is not None else 0.0
                    for c in clusters]
        p_max    = max(p_values) if p_values else 0.0

        if p_max <= 0:
            print("  No meaningful persistence signal — Stage 2 cannot classify.")
            suspicious = []
        else:
            dominance_tolerance = 0.8   # matches weak_cluster_correction default
            benefit_threshold   = 0.2
            dominance_floor     = dominance_tolerance * p_max

            print(f"  P_max = {p_max:.4f}")
            print(f"  dominance_tolerance = {dominance_tolerance}")
            print(f"  dominance floor = {dominance_floor:.4f}")
            print()
            print(f"  {'ID':>4}  {'P_k':>8}  {'status':>10}")

            dominant_ids = set()
            weak_list    = []
            for c in sorted(clusters,
                            key=lambda c: -(c.max_persistence or 0.0)):
                pk     = c.max_persistence if c.max_persistence is not None else 0.0
                status = "dominant" if pk >= dominance_floor else "WEAK"
                print(f"  {c.id:>4}  {pk:>8.4f}  {status:>10}")
                if pk >= dominance_floor:
                    dominant_ids.add(c.id)
                else:
                    weak_list.append(c)

            suspicious = weak_list

            if suspicious:
                print(f"\n  *** {len(suspicious)} weak cluster(s) to process: "
                    f"{[c.id for c in suspicious]} ***")
            else:
                print(f"\n  All clusters are dominant — nothing to do in Stage 2.")

        print("\n" + "═" * 60 + "\n")

    def __repr__(self):
        return (f"ClusterCollection("
                f"n_clusters={self.n_clusters()}, "
                f"n_noise={len(self._noise_atoms)}, "
                f"report={self.report})")