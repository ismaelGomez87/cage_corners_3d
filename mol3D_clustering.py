
# File: mol3D_clustering.py
#
# Cluster detection and correction for 3D cage molecules.
#
# Structure:
#   CorrectionAction      — single logged correction event
#   CorrectionReport      — full audit trail for one molecule
#   Cluster               — group of external atoms forming one corner
#   ClusterCollection     — orchestrates clustering + second-round correction
#
# The public entry point is ClusterCollection.build(), which replaces
# the previous standalone cluster_external_atoms() function.
# detect_corners() in mol3D_molecule.py should be updated to call it.

import warnings
import numpy as np
from collections import defaultdict, deque
from sklearn.cluster import DBSCAN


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
        Derived from the MAD Z-score magnitude for distance-based triggers,
        or from the suspicion score ratio for internal triggers.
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

    Attributes
    ----------
    was_triggered : bool
        True if any correction was applied or flagged.
    actions : list[CorrectionAction]
        Ordered list of all corrections applied.
    original_cluster_count : int
        Number of clusters before correction.
    final_cluster_count : int
        Number of clusters after correction.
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

    Atoms are stored as direct references to Atom3D objects, so any
    attribute update on the atom is immediately visible here.

    Attributes
    ----------
    id : int
        Cluster identifier, matching the DBSCAN label.
    atoms : list[Atom3D]
        Direct references to the atoms in this cluster.
    correction_flag : str or None
        Set by CorrectionReport actions: 'merged', 'removed', 'reviewed', or None.
    """

    def __init__(self, cluster_id, atoms):
        self.id               = cluster_id
        self.atoms            = list(atoms)
        self.correction_flag  = None

        # Computed properties — call recompute() to refresh after atom changes
        self._centre           = None
        self._mean_persistence = None
        self._max_persistence  = None
        self._suspicion_score  = None

        self.recompute()

    # ── Geometry ─────────────────────────────────────────────────────────────

    def recompute(self):
        """
        Recomputes geometric centre, mean persistence, and max persistence
        from current atom list. Must be called after atoms are added or removed.
        """
        if not self.atoms:
            self._centre          = None
            self._mean_persistence = None
            self._max_persistence  = None
            return

        positions = np.array([a.get_position() for a in self.atoms])
        self._centre = positions.mean(axis=0)

        # Use radial_excess as persistence proxy if AtomPersistence is not
        # yet computed; fall back to distance_to_ellipsoid if neither is set.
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

    # ── Mutation ─────────────────────────────────────────────────────────────

    def merge_with(self, other, new_id=None):
        """
        Absorbs all atoms from another cluster into this one.
        Updates the cluster label on each absorbed atom.
        Recomputes geometry after merging.
        """
        for atom in other.atoms:
            atom.set_cluster_label(self.id)
            self.atoms.append(atom)
        other.atoms = []
        other.correction_flag = "removed_by_merge"
        if new_id is not None:
            self.id = new_id
        self.recompute()

    def absorb_noise_atoms(self, noise_atoms):
        """
        Absorbs a list of noise atoms (label=-1) into this cluster.
        Used when noise atoms sit between two merging clusters.
        """
        for atom in noise_atoms:
            atom.set_cluster_label(self.id)
            self.atoms.append(atom)
        self.recompute()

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
        collection.run_correction()     — applies second-round fixes
        collection.sync_atom_labels()   — pushes corrected labels to atoms
        collection.report               — CorrectionReport for upstream logging
    """

    # ── Construction ──────────────────────────────────────────────────────────

    def __init__(self, molecule, ellipsoid):
        self._molecule    = molecule
        self._ellipsoid   = ellipsoid
        self._clusters    = {}          # dict[int, Cluster]
        self._noise_atoms = []          # atoms with DBSCAN label -1
        self._adjacency   = defaultdict(set)
        self.report       = None

    @classmethod
    def build(cls, molecule, ellipsoid, strategy="euclidean", **kwargs):
        """
        Factory method. Runs the chosen clustering strategy on the molecule's
        external atoms, constructs Cluster objects, and returns the collection.

        Parameters
        ----------
        molecule : Molecule3D
        ellipsoid : Ellipsoid
        strategy : str
            'euclidean' or 'spherical'
        **kwargs
            Passed through to the underlying DBSCAN call.

        Returns
        -------
        ClusterCollection
        """
        collection = cls(molecule, ellipsoid)

        # Build bond adjacency list from relevant bonds (local indices)
        for i, j in molecule.get_relevant_bond_indices():
            collection._adjacency[i].add(j)
            collection._adjacency[j].add(i)

        # Run clustering strategy → assigns labels to atoms
        if strategy == "euclidean":
            labels, atoms = collection._cluster_euclidean(**kwargs)
        elif strategy == "spherical":
            labels, atoms = collection._cluster_spherical(**kwargs)
        else:
            raise ValueError(f"Unknown clustering strategy: {strategy}")

        # Separate noise from clustered atoms and build Cluster objects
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

    # ── Clustering strategies (private) ───────────────────────────────────────

    def _cluster_euclidean(self, eps=2.0, min_samples=1):
        """
        DBSCAN on raw 3D Cartesian coordinates of external atoms.
        Returns (labels, atoms) aligned lists.
        """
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
        """
        DBSCAN on angular directions from the ellipsoid centre, using
        precomputed arc-length distances. Clusters atoms by the direction
        they protrude from the ellipsoid, making it scale-invariant.
        Returns (labels, atoms) aligned lists.
        """
        external_atoms = self._molecule.get_external_atoms()
        if not external_atoms:
            return [], []

        directions, selected = [], []
        for atom in external_atoms:
            u = self._molecule.get_atom_unit_direction(
                atom,
                ellipsoid=self._ellipsoid,
                use_ellipsoid_frame=use_ellipsoid_frame
            )
            if u is None:
                continue
            if excess_quantile is not None and atom.radial_excess is not None:
                pass  # optional protrusion filter hook — not yet implemented
            directions.append(u)
            selected.append(atom)

        if not directions:
            return [], []

        X    = np.asarray(directions)
        dots = np.clip(X @ X.T, -1.0, 1.0)
        D    = np.arccos(dots)

        labels = DBSCAN(
            eps=eps_angle,
            min_samples=min_samples,
            metric="precomputed"
        ).fit_predict(D)

        for atom, label in zip(selected, labels):
            atom.set_cluster_label(label)

        return list(labels), selected

    # ── Accessors ─────────────────────────────────────────────────────────────

    def get_clusters(self):
        """ Returns all active (non-empty) Cluster objects. """
        return [c for c in self._clusters.values() if c.n_atoms > 0]

    def get_cluster(self, cluster_id):
        return self._clusters.get(cluster_id)

    def n_clusters(self):
        return len(self.get_clusters())

    # ── Second-round correction ───────────────────────────────────────────────

    def run_correction(self, mad_z_threshold=2.0, gap_dominance_ratio=2.0,
                   benefit_threshold=0.2, bfs_hop_limit=10):
        """
        Top-level correction orchestrator. Runs both correction stages in order
        on the current clustering and logs all actions to self.report.

        Stage 1 — split_correction()
            Detects and merges spuriously split clusters using MAD Z-score
            on inter-cluster distances. High-persistence pairs are merged
            unconditionally; mixed-persistence pairs use benefit scoring.

        Stage 2 — weak_cluster_correction()
            Detects weak or artefact clusters via σ gap statistic and either
            merges them into suitable receivers or removes them.

        Parameters
        ----------
        mad_z_threshold : float
            Z-score threshold for split detection in Stage 1. Default 2.0.
        gap_dominance_ratio : float
            Gap dominance threshold for weak cluster detection in Stage 2.
            Default 2.0.
        benefit_threshold : float
            Minimum transfer benefit for merge decisions. Default 0.2.
        bfs_hop_limit : int
            BFS hop limit for noise atom absorption. Default 10.
        """
        self.split_correction(
            mad_z_threshold=mad_z_threshold,
            bfs_hop_limit=bfs_hop_limit
        )
        self.weak_cluster_correction(
            gap_dominance_ratio=gap_dominance_ratio,
            benefit_threshold=benefit_threshold,
            bfs_hop_limit=bfs_hop_limit
        )
        self.report.final_cluster_count = self.n_clusters()


    def weak_cluster_correction(self, gap_dominance_ratio=2.0,
                             benefit_threshold=0.2, bfs_hop_limit=10):
        """
        Stage 2 correction — detects and handles weak or artefact clusters.

        Operates on the cluster landscape after split_correction() has run.
        Uses a gap statistic on the σ distribution to identify clusters that
        are either low-persistence or under-represented relative to others,
        then either merges them into a suitable receiver or removes them.

        Parameters
        ----------
        gap_dominance_ratio : float
            The largest relative gap in σ must be this many times larger than
            the second largest to trigger any correction. Default 2.0.
        benefit_threshold : float
            Minimum transfer benefit B(j→i) required to merge a suspicious
            cluster. Below this it is removed. Default 0.2.
        bfs_hop_limit : int
            BFS hop limit for noise atom absorption. Default 10.
        """
        clusters = self.get_clusters()
        if len(clusters) < 2:
            return

        # ── Stage 1: suspicion scores + gap detection ─────────────────────────
        suspicious = self._find_suspicious_clusters(
            clusters, gap_dominance_ratio
        )

        if not suspicious:
            self.report.final_cluster_count = self.n_clusters()
            return

        # ── Stage 2: process suspicious clusters most-suspicious first ────────
        # Sort ascending by σ_k so weakest is handled first.
        # After each action, n_atoms of receivers updates automatically via
        # Cluster.recompute(), so B(j→i) is always recomputed on current state.
        suspicious_sorted = sorted(suspicious, key=lambda c: c._suspicion_score)

        # Non-suspicious clusters form the receiver pool
        suspicious_ids = {c.id for c in suspicious_sorted}

        for weak in suspicious_sorted:
            if weak.n_atoms == 0:
                continue    # already consumed by a prior merge

            receivers = [c for c in self.get_clusters()
                        if c.id not in suspicious_ids and c.n_atoms > 0]

            self._decide(weak, receivers, benefit_threshold, bfs_hop_limit)

        self.report.final_cluster_count = self.n_clusters()

    
    def _atom_persistence(self, atom):
        """
        Returns the persistence score for a single atom, using the best
        available source: AtomPersistence score > radial_excess > distance.
        Shared helper used by suspicion score and benefit computations.
        """
        p = atom.get_persistence()
        if p is not None:
            return p.score
        if atom.radial_excess is not None:
            return max(0.0, atom.radial_excess)
        d = atom.get_distance_to_ellipsoid()
        return d if d is not None else 0.0

    def _find_suspicious_clusters(self, clusters, gap_dominance_ratio):
        """
        Identifies suspicious clusters via a gap statistic on the σ distribution.

            σ_k = P_k * sqrt( n_k / Ñ )

        where P_k = max persistence in cluster k, Ñ = median cluster size.
        Persistence is weighted directly (not under a square root) so that
        a high-persistence cluster can never be dragged into suspicion by
        a low atom count alone.

        Clusters with max persistence >= PERSISTENCE_PROTECTION_THRESHOLD are
        unconditionally excluded from the gap analysis — they are genuine corners
        regardless of atom count and are only available as receivers in Stage 2.

        The gap statistic operates on the remaining candidates:
            g_k = ( σ_{k+1} - σ_k ) / σ_{k+1}

        A cut is applied only if the largest gap dominates the second largest
        by at least gap_dominance_ratio, preventing spurious corrections when
        the σ distribution is uniform.

        Returns list of Cluster objects below the dominant gap, or [] if no
        significant gap is found or too few unprotected candidates exist.
        """
        PERSISTENCE_PROTECTION_THRESHOLD = 0.9

        n        = len(clusters)
        n_median = np.median([c.n_atoms for c in clusters])
        if n_median == 0:
            return []

        # Compute σ_k for all clusters — persistence weighted directly so
        # high-persistence single-atom clusters score high, not near zero
        for c in clusters:
            pk = c.max_persistence if c.max_persistence is not None else 0.0
            c._suspicion_score = pk * np.sqrt(c.n_atoms / n_median)

        # Unconditionally protect high-persistence clusters from the gap analysis.
        # They are genuine corners and must never be flagged as suspicious,
        # regardless of how the gap statistic lands.
        protected_ids = {
            c.id for c in clusters
            if (c.max_persistence is not None and
                c.max_persistence >= PERSISTENCE_PROTECTION_THRESHOLD)
        }

        # Gap statistic runs only on unprotected candidates
        candidates = sorted(
            [c for c in clusters if c.id not in protected_ids],
            key=lambda c: c._suspicion_score
        )

        if len(candidates) < 2:
            # Not enough unprotected clusters to form a meaningful gap
            return []

        sigmas = np.array([c._suspicion_score for c in candidates])

        # Relative gaps between consecutive σ values
        gaps = np.array([
            (sigmas[k+1] - sigmas[k]) / sigmas[k+1]
            if sigmas[k+1] > 1e-10 else 0.0
            for k in range(len(candidates) - 1)
        ])

        if gaps.max() < 1e-10:
            return []

        # Gap dominance check — largest gap must be sufficiently larger than
        # the second to avoid corrections when the distribution is uniform
        sorted_gaps = np.sort(gaps)[::-1]
        largest_gap = sorted_gaps[0]
        second_gap  = sorted_gaps[1] if len(sorted_gaps) > 1 else 0.0

        if second_gap < 1e-10 or (largest_gap / second_gap) < gap_dominance_ratio:
            return []

        # All unprotected candidates below the dominant gap are suspicious
        cut_idx    = int(np.argmax(gaps))
        suspicious = candidates[:cut_idx + 1]
        return suspicious

    def _transfer_benefit(self, weak, receiver, d_tilde):
        """
        Computes the transfer benefit of absorbing weak cluster j into receiver i:

            B(j→i) = P_i * (1 - n_i / Ñ) * exp(-D_ij / d̃)

        where:
            P_i    — max persistence of the receiver (is it a real corner?)
            n_i    — current atom count of the receiver
            Ñ      — median cluster size across all current clusters
            D_ij   — distance between geometric centres
            d̃      — median inter-cluster distance (scale normalisation)

        B > 0 only when the receiver is a genuine corner (P_i > 0) AND currently
        under-represented (n_i < Ñ) AND spatially close to the weak cluster.
        """
        all_clusters = self.get_clusters()
        n_tilde      = np.median([c.n_atoms for c in all_clusters])
        if n_tilde == 0:
            return 0.0

        pi    = receiver.max_persistence if receiver.max_persistence is not None else 0.0
        ni    = receiver.n_atoms
        d_ij  = np.linalg.norm(weak.centre - receiver.centre)

        return pi * (1.0 - ni / n_tilde) * np.exp(-d_ij / d_tilde)

    def _decide(self, weak, receivers, benefit_threshold, bfs_hop_limit):
        """
        For a single suspicious cluster, finds the best receiver via the
        transfer benefit score and either merges or removes the weak cluster.

        The median inter-cluster distance d̃ is recomputed from the current
        state of all clusters so it reflects any prior merges in this round.

        MERGE: weak is absorbed into best receiver, noise atoms between them
            are also absorbed to avoid orphaned atoms.
        REMOVE: weak cluster's atoms are demoted to noise (label -1).
        """
        if not receivers:
            # No valid receivers — remove unconditionally
            self._remove_cluster(weak, reason="No valid receivers available.")
            return

        # Compute current median inter-cluster distance for distance scaling
        all_clusters = self.get_clusters()
        centres      = np.array([c.centre for c in all_clusters if c.n_atoms > 0])
        if len(centres) >= 2:
            diff    = centres[:, None, :] - centres[None, :, :]
            D_all   = np.sqrt((diff ** 2).sum(axis=-1))
            np.fill_diagonal(D_all, np.inf)
            d_tilde = float(np.median(D_all[D_all < np.inf]))
        else:
            d_tilde = 1.0   # fallback — only one cluster left

        # Find best receiver
        best_receiver = None
        best_benefit  = -np.inf
        for r in receivers:
            b = self._transfer_benefit(weak, r, d_tilde)
            if b > best_benefit:
                best_benefit  = b
                best_receiver = r

        if best_benefit > benefit_threshold:
            # ── MERGE ────────────────────────────────────────────────────────
            noise_between = self._noise_atoms_between(weak, best_receiver)
            weak_id       = weak.id
            best_receiver.merge_with(weak)
            if noise_between:
                best_receiver.absorb_noise_atoms(noise_between)
                for a in noise_between:
                    self._noise_atoms.remove(a)
            del self._clusters[weak_id]
            self.report.add(CorrectionAction(
                action_type       = "MERGE",
                clusters_involved = [weak_id, best_receiver.id],
                reason            = (f"Suspicious cluster (σ={weak._suspicion_score:.3f}) "
                                    f"merged into C{best_receiver.id} "
                                    f"(B={best_benefit:.3f} > threshold={benefit_threshold})"),
                confidence        = best_benefit
            ))
        else:
            # ── REMOVE ───────────────────────────────────────────────────────
            self._remove_cluster(
                weak,
                reason=(f"Suspicious cluster (σ={weak._suspicion_score:.3f}), "
                        f"best transfer benefit {best_benefit:.3f} "
                        f"below threshold {benefit_threshold}. No suitable receiver.")
            )

    def _remove_cluster(self, cluster, reason=""):
        """
        Demotes all atoms in a cluster to noise and removes it from the collection.
        Shared helper used by _decide and edge cases in run_correction.
        """
        cluster.correction_flag = "removed"
        for atom in cluster.atoms:
            atom.set_cluster_label(-1)
            self._noise_atoms.append(atom)
        cluster_id   = cluster.id
        cluster.atoms = []
        del self._clusters[cluster_id]
        self.report.add(CorrectionAction(
            action_type       = "REMOVE",
            clusters_involved = [cluster_id],
            reason            = reason,
            confidence        = 0.8
        ))


    def _bfs_distance(self, cluster_i, cluster_j, hop_limit=10):
        """
        BFS on the relevant-bond graph (local indices) to find the minimum
        number of bonds between any atom in cluster_i and any atom in cluster_j.
        Bounded at hop_limit for efficiency — returns hop_limit+1 if not reached,
        which is treated as 'topologically distant' by the caller.
        """
        targets = cluster_j.local_indices()
        queue   = deque()
        visited = set()

        # Initialise BFS from all atoms in cluster_i simultaneously
        for idx in cluster_i.local_indices():
            queue.append((idx, 0))
            visited.add(idx)

        while queue:
            current, hops = queue.popleft()

            if hops > hop_limit:
                return hop_limit + 1

            if current in targets:
                return hops

            for neighbour in self._adjacency[current]:
                if neighbour not in visited:
                    visited.add(neighbour)
                    queue.append((neighbour, hops + 1))

        return hop_limit + 1    # clusters not connected within hop_limit

    def _noise_atoms_between(self, cluster_i, cluster_j):
        """
        Returns noise atoms (label=-1) that lie topologically between two clusters,
        i.e. reachable from either cluster within 1 bond hop.
        These are absorbed into the merged cluster to avoid orphaned atoms.
        """
        boundary_indices = (
            cluster_i.local_indices() | cluster_j.local_indices()
        )
        candidates = []
        for atom in self._noise_atoms:
            idx = atom.get_local_index()
            if self._adjacency[idx] & boundary_indices:
                candidates.append(atom)
        return candidates
    
    def _flagged_pairs(self, clusters, mad_z_threshold=2.0):
        """
        Detects anomalously close cluster pairs via MAD Z-score on nearest-neighbour
        distances between geometric centres.

        For each cluster, its nearest-neighbour distance d_k^min is computed.
        A pair (i,j) is flagged if their mutual distance is an outlier on the
        low end of the {d_k^min} distribution:

            z_k = (d_k^min - median(d^min)) / MAD(d^min)

        Pairs where both clusters have z < -mad_z_threshold are flagged.
        Sorted most anomalous first (most negative z-score).

        Returns list of (Cluster_i, Cluster_j, z_score) tuples.
        """
        n = len(clusters)
        if n < 2:
            return []

        centres = np.array([c.centre for c in clusters])
        diff    = centres[:, None, :] - centres[None, :, :]
        D       = np.sqrt((diff ** 2).sum(axis=-1))
        np.fill_diagonal(D, np.inf)

        nn_distances = D.min(axis=1)
        median_nn    = np.median(nn_distances)
        mad          = np.median(np.abs(nn_distances - median_nn))

        if mad < 1e-10:
            return []

        z_scores = (nn_distances - median_nn) / mad

        seen, flagged = set(), []
        for idx in range(n):
            if z_scores[idx] < -mad_z_threshold:
                nn_idx = int(np.argmin(D[idx]))
                pair   = tuple(sorted((idx, nn_idx)))
                if pair not in seen:
                    seen.add(pair)
                    ci, cj = clusters[pair[0]], clusters[pair[1]]
                    z_pair = min(z_scores[pair[0]], z_scores[pair[1]])
                    flagged.append((ci, cj, float(z_pair)))

        flagged.sort(key=lambda x: x[2])
        return flagged
    
    def split_correction(self, mad_z_threshold=2.0, bfs_hop_limit=10):
        """
        Stage 1 correction — detects and merges spuriously split clusters.

        A split is identified when two clusters are anomalously close to each
        other relative to the global inter-cluster distance pattern (MAD Z-score).
        Both clusters having high persistence is sufficient evidence to merge —
        no quality gate is applied here since the problem is purely geometric.

        If one cluster is clearly weaker (lower max persistence), the pair is
        passed to _decide() for the merge-vs-remove logic from Stage 2.

        Distances are recomputed after each merge so subsequent pairs reflect
        the updated cluster landscape.

        Parameters
        ----------
        mad_z_threshold : float
            How many MAD units below the median NN distance a pair must be
            to be flagged as a spurious split. Default 2.0.
        bfs_hop_limit : int
            BFS hop limit for noise atom absorption between merging clusters.
        """
        clusters = self.get_clusters()
        if len(clusters) < 2:
            return

        flagged = self._flagged_pairs(clusters, mad_z_threshold)
        if not flagged:
            return

        for ci, cj, z_score in flagged:
            # Skip if either cluster was already consumed by a prior merge
            if ci.n_atoms == 0 or cj.n_atoms == 0:
                continue
            # Recheck: after prior merges this pair may no longer be anomalous
            # Recompute current clusters and distances
            current   = self.get_clusters()
            if len(current) < 2:
                break
            flagged_now = self._flagged_pairs(current, mad_z_threshold)
            flagged_ids = {(a.id, b.id) for a, b, _ in flagged_now}
            if (ci.id, cj.id) not in flagged_ids and (cj.id, ci.id) not in flagged_ids:
                continue   # no longer anomalous after prior corrections

            pi, pj = ci.max_persistence, cj.max_persistence
            THRESH = 0.9

            if pi >= THRESH and pj >= THRESH:
                # Both strong — unconditional merge, absorb into the larger cluster
                anchor, donor = (ci, cj) if ci.n_atoms >= cj.n_atoms else (cj, ci)
                noise_between = self._noise_atoms_between(anchor, donor)
                donor_id      = donor.id
                anchor.merge_with(donor)
                if noise_between:
                    anchor.absorb_noise_atoms(noise_between)
                    for a in noise_between:
                        self._noise_atoms.remove(a)
                del self._clusters[donor_id]
                self.report.add(CorrectionAction(
                    action_type       = "MERGE",
                    clusters_involved = [anchor.id, donor_id],
                    reason            = (f"Spurious split detected (z={z_score:.3f}): "
                                        f"both clusters have high persistence "
                                        f"(P={pi:.3f}, P={pj:.3f}). "
                                        f"Merged into C{anchor.id}."),
                    confidence        = abs(z_score)
                ))
            else:
                # One is weaker — delegate to benefit-based decision
                # Treat the weaker as suspicious, the stronger as the receiver pool
                weak     = ci if pi < pj else cj
                strong   = [cj if pi < pj else ci]
                # Compute d_tilde for benefit score
                centres  = np.array([c.centre for c in self.get_clusters()
                                    if c.n_atoms > 0])
                if len(centres) >= 2:
                    diff    = centres[:, None, :] - centres[None, :, :]
                    D_all   = np.sqrt((diff ** 2).sum(axis=-1))
                    np.fill_diagonal(D_all, np.inf)
                    d_tilde = float(np.median(D_all[D_all < np.inf]))
                else:
                    d_tilde = 1.0
                self._decide(weak, strong, benefit_threshold=0.0, bfs_hop_limit=bfs_hop_limit)


    def sync_atom_labels(self):
        """
        Pushes the corrected cluster labels from Cluster objects back to atoms.
        Call this after run_correction() to keep atom._cluster_label consistent
        with the final ClusterCollection state.
        Noise atoms and atoms from removed clusters get label -1.
        """
        for cluster in self.get_clusters():
            for atom in cluster.atoms:
                atom.set_cluster_label(cluster.id)
        for atom in self._noise_atoms:
            atom.set_cluster_label(-1)

    def debug_correction(self, mad_z_threshold=2.0, gap_dominance_ratio=2.0,
                        benefit_threshold=0.2, bfs_hop_limit=10):
        """
        Prints a full diagnostic trace of what run_correction() would do,
        without applying any changes. Shows both Stage 1 and Stage 2 analysis.
        Safe to call before run_correction().
        """
        clusters = self.get_clusters()
        n        = len(clusters)

        print("\n" + "═"*60)
        print(f"  CLUSTER COLLECTION DEBUG  —  {n} clusters")
        print("═"*60)

        if n < 2:
            print("  Less than 2 clusters — nothing to correct.")
            return

        # ── Cluster summary ───────────────────────────────────────────────────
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

        # ── Inter-cluster distance matrix ─────────────────────────────────────
        print("\n── Inter-cluster distance matrix (geometric centres) ────────")
        centres = np.array([c.centre for c in clusters])
        diff    = centres[:, None, :] - centres[None, :, :]
        D       = np.sqrt((diff ** 2).sum(axis=-1))
        np.fill_diagonal(D, np.inf)
        ids     = [c.id for c in clusters]
        header  = "        " + "".join(f"  C{cid:>3}" for cid in ids)
        print(header)
        for i, ci in enumerate(clusters):
            row = f"  C{ci.id:>3}  "
            for j in range(n):
                val = D[i, j]
                row += f"  {val:>5.2f}" if not np.isinf(val) else "    inf"
            print(row)

        # ── Stage 1: split detection ──────────────────────────────────────────
        print("\n── Stage 1: split detection (MAD Z-score) ───────────────────")
        nn_distances = D.min(axis=1)
        median_nn    = np.median(nn_distances)
        mad          = np.median(np.abs(nn_distances - median_nn))
        z_scores     = (nn_distances - median_nn) / mad if mad > 1e-10 else np.zeros(n)

        print(f"  median NN distance : {median_nn:.4f}")
        print(f"  MAD                : {mad:.4f}")
        print(f"  threshold          : z < -{mad_z_threshold}")
        print()
        print(f"  {'ID':>4}  {'NN dist':>8}  {'Z-score':>8}  {'flagged?':>10}")
        for i, c in enumerate(clusters):
            flagged = "*** YES ***" if z_scores[i] < -mad_z_threshold else "no"
            print(f"  {c.id:>4}  {nn_distances[i]:>8.4f}  "
                f"{z_scores[i]:>8.3f}  {flagged:>10}")

        flagged_pairs = self._flagged_pairs(clusters, mad_z_threshold)
        if flagged_pairs:
            print(f"\n  Flagged pairs (most anomalous first):")
            THRESH = 0.9
            for ci, cj, z in flagged_pairs:
                pi, pj = ci.max_persistence, cj.max_persistence
                if pi >= THRESH and pj >= THRESH:
                    decision = f"PREDICTED: MERGE (both high persistence)"
                else:
                    decision = f"PREDICTED: benefit-based decision"
                print(f"    (C{ci.id}, C{cj.id})  z={z:.3f}  "
                    f"P=({pi:.3f},{pj:.3f})  → {decision}")
        else:
            print(f"\n  No anomalously close pairs detected.")

        # ── Stage 2: weak cluster detection ───────────────────────────────────
        print("\n── Stage 2: weak cluster detection (σ gap statistic) ────────")

        suspicious = self._find_suspicious_clusters(clusters, gap_dominance_ratio)

        PERSISTENCE_PROTECTION_THRESHOLD = 0.9
        protected  = [c for c in clusters
                    if c.max_persistence is not None
                    and c.max_persistence >= PERSISTENCE_PROTECTION_THRESHOLD]
        candidates = [c for c in clusters
                    if c.id not in {p.id for p in protected}]

        if protected:
            print(f"\n  Protected (max_persistence ≥ {PERSISTENCE_PROTECTION_THRESHOLD}):")
            for c in protected:
                print(f"    C{c.id}  P={c.max_persistence:.4f}  "
                    f"σ={c._suspicion_score:.4f}")

        print(f"\n  {'ID':>4}  {'σ_k':>8}  (candidates, sorted ascending)")
        for c in sorted(candidates, key=lambda c: c._suspicion_score):
            flag = "  *** suspicious ***" if c in suspicious else ""
            print(f"  {c.id:>4}  {c._suspicion_score:>8.4f}{flag}")

        if len(candidates) >= 3:
            sigmas       = np.array(sorted([c._suspicion_score
                                            for c in candidates]))
            gaps         = np.array([
                (sigmas[k+1] - sigmas[k]) / sigmas[k+1]
                if sigmas[k+1] > 1e-10 else 0.0
                for k in range(len(candidates) - 1)
            ])
            sorted_cands = sorted(candidates, key=lambda c: c._suspicion_score)
            sorted_gaps  = np.sort(gaps)[::-1]
            largest      = sorted_gaps[0]
            second       = sorted_gaps[1] if len(sorted_gaps) > 1 else 0.0
            ratio        = largest / second if second > 1e-10 else np.inf
            cut_idx      = int(np.argmax(gaps))

            print(f"\n  Relative gaps (candidates only):")
            for k in range(len(gaps)):
                marker = " *** DOMINANT GAP ***" if k == cut_idx else ""
                print(f"    σ[C{sorted_cands[k].id}]→"
                    f"σ[C{sorted_cands[k+1].id}]"
                    f"  gap={gaps[k]:.4f}{marker}")

            print(f"\n  Largest gap    : {largest:.4f}")
            print(f"  Second gap     : {second:.4f}")
            print(f"  Dominance ratio: {ratio:.2f}  "
                f"(threshold={gap_dominance_ratio})")

            if suspicious:
                print(f"\n  *** {len(suspicious)} suspicious cluster(s): "
                    f"{[c.id for c in suspicious]} ***")
            else:
                print(f"\n  No suspicious clusters detected.")
        else:
            print("  Not enough unprotected candidates (need >= 3).")

        if suspicious:
            print("\n── Transfer benefit scores ──────────────────────────────────")
            suspicious_ids = {c.id for c in suspicious}
            receivers      = [c for c in clusters
                            if c.id not in suspicious_ids and c.n_atoms > 0]
            centres_arr    = np.array([c.centre for c in clusters
                                    if c.n_atoms > 0])
            if len(centres_arr) >= 2:
                diff_b  = centres_arr[:, None, :] - centres_arr[None, :, :]
                D_b     = np.sqrt((diff_b ** 2).sum(axis=-1))
                np.fill_diagonal(D_b, np.inf)
                d_tilde = float(np.median(D_b[D_b < np.inf]))
            else:
                d_tilde = 1.0
            print(f"  d̃ = {d_tilde:.4f}")

            for weak in sorted(suspicious, key=lambda c: c._suspicion_score):
                print(f"\n  Weak cluster C{weak.id} "
                    f"(σ={weak._suspicion_score:.4f}, "
                    f"P={weak.max_persistence:.4f}, n={weak.n_atoms})")
                best_b, best_r = -np.inf, None
                for r in receivers:
                    b    = self._transfer_benefit(weak, r, d_tilde)
                    flag = (" ← best" if b == max(
                        self._transfer_benefit(weak, rr, d_tilde)
                        for rr in receivers) else "")
                    print(f"    → C{r.id}  P_i={r.max_persistence:.4f}  "
                        f"n_i={r.n_atoms}  "
                        f"D={np.linalg.norm(weak.centre - r.centre):.4f}  "
                        f"B={b:.4f}{flag}")
                    if b > best_b:
                        best_b, best_r = b, r
                if best_b > benefit_threshold:
                    print(f"    → PREDICTED: MERGE C{weak.id} "
                        f"into C{best_r.id} (B={best_b:.4f})")
                else:
                    print(f"    → PREDICTED: REMOVE C{weak.id} "
                        f"(best B={best_b:.4f} ≤ {benefit_threshold})")

        print("\n" + "═"*60 + "\n")

    def __repr__(self):
        return (f"ClusterCollection("
                f"n_clusters={self.n_clusters()}, "
                f"n_noise={len(self._noise_atoms)}, "
                f"report={self.report})")


