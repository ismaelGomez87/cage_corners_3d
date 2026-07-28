# File: geometry.py
import os
import warnings
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import minimize



class Ellipsoid:
    def __init__(self, center  = None, radii = None, rotation = None):
        self.center = center
        self.radii = radii
        self.rotation = rotation

        # Quadratic form matrix A = R * diag(1/a^2, 1/b^2, 1/c^2) * R.T
        if center is not None and radii is not None and rotation is not None:
            self.compute_quadratic_form()


    def compute_quadratic_form(self):
        if self.center is not None and self.radii is not None and self.rotation is not None:
            # Ensure radii is a 1D array        
            D = np.diag(1.0 / np.square(self.radii))
            self.A = self.rotation @ D @ self.rotation.T

    def distance(self, point):
        x = point - self.center
        return np.abs(x @ self.A @ x - 1.0)

    
    
    #-----------------------------------------------#
    #####       ELLIPSOID COMPUTING METHODS     #####
    #-----------------------------------------------#

    ###         STRATEGY 1
    def fit_geometric_ellipsoid(self, points, regularization=1e-5):
        """
        Pure geometric least squares ellipsoid fit. No fallbacks.
        Raises ValueError if the optimizer produces a non-positive-definite matrix.
        Returns: center, radii, rotation
        """
        N, d = points.shape
        assert d == 3, "Only 3D data supported"

        center0 = np.mean(points, axis=0)
        cov = np.cov(points - center0, rowvar=False)
        A0 = np.linalg.inv(cov + np.eye(3) * regularization)

        def pack_params(A, c):
            return np.hstack([A[np.triu_indices(3)], c])

        def unpack_params(params):
            A = np.zeros((3, 3))
            A[np.triu_indices(3)] = params[:6]
            A = A + A.T - np.diag(np.diag(A))
            c = params[6:]
            return A, c

        def loss(params):
            A, c = unpack_params(params)
            residuals = [(p - c).T @ A @ (p - c) - 1 for p in points]
            return np.sum(np.square(residuals)) + regularization * np.linalg.norm(A)

        init_params = pack_params(A0, center0)
        result = minimize(loss, init_params, method='BFGS')
        A_fit, c_fit = unpack_params(result.x)

        evals, evecs = np.linalg.eigh(A_fit)
        if np.any(evals <= 0):
            raise ValueError("Fitted ellipsoid matrix is not positive definite.")

        radii = 1.0 / np.sqrt(evals)
        rotation = evecs
        return c_fit, radii, rotation


    ###         STRATEGY 2
    def fit_geometric_ellipsoid_regularized(self, points, regularization=1e-2, center_weight=100.0):
        """
        Geometric fit with stronger regularization and a centre-anchor penalty
        to prevent the optimizer drifting far from the point cloud.
        Raises ValueError if the result is still not positive definite.
        Returns: center, radii, rotation
        """
        N, d = points.shape
        assert d == 3, "Only 3D data supported"

        center0 = np.mean(points, axis=0)
        cov = np.cov(points - center0, rowvar=False)
        A0 = np.linalg.inv(cov + np.eye(3) * regularization)
        max_atom_radius = np.max(np.linalg.norm(points - center0, axis=1))

        def pack_params(A, c):
            return np.hstack([A[np.triu_indices(3)], c])

        def unpack_params(params):
            A = np.zeros((3, 3))
            A[np.triu_indices(3)] = params[:6]
            A = A + A.T - np.diag(np.diag(A))
            c = params[6:]
            return A, c

        def loss(params):
            A, c = unpack_params(params)
            residuals = [(p - c).T @ A @ (p - c) - 1 for p in points]
            # stronger Tikhonov + centre-anchor penalty
            center_penalty = (np.linalg.norm(c - center0) / max_atom_radius) ** 2
            return (np.sum(np.square(residuals))
                    + regularization * np.linalg.norm(A)
                    + center_weight * center_penalty)

        init_params = pack_params(A0, center0)
        result = minimize(loss, init_params, method='BFGS')
        A_fit, c_fit = unpack_params(result.x)

        evals, evecs = np.linalg.eigh(A_fit)
        if np.any(evals <= 0):
            raise ValueError("Regularized fit: matrix still not positive definite.")

        radii = 1.0 / np.sqrt(evals)
        rotation = evecs
        return c_fit, radii, rotation


    ###
    def _center_is_degenerate(self, center, points, tolerance_factor=2.0):
        """
        Returns True if the fitted center is suspiciously far from the point cloud.
        Threshold: tolerance_factor * max distance from centroid to any atom.
        """
        centroid = np.mean(points, axis=0)
        max_atom_radius = np.max(np.linalg.norm(points - centroid, axis=1))
        center_drift = np.linalg.norm(center - centroid)
        return center_drift > tolerance_factor * max_atom_radius


    ###
    def _store_ellipsoid(self, center, radii, rotation):
        """ Store ellipsoid parameters and recompute quadratic form. """
        self.center = center
        self.radii = radii
        self.rotation = rotation
        self.compute_quadratic_form()



    ###     STRATEGY 3
    def _fit_with_perturbation(self, points, n_trials=10, noise_scale=0.1,
                                regularization=1e-2, center_weight=10.0,
                                tolerance_factor=2.0):
        """
        Attempts geometric regularized fit with small random perturbations
        to break degenerate symmetry. Returns the best result across trials
        ranked by residual on the ORIGINAL (unperturbed) points.
        Returns: center, radii, rotation, or raises RuntimeError if all fail.
        """
        centroid      = np.mean(points, axis=0)
        max_r         = np.max(np.linalg.norm(points - centroid, axis=1))
        noise_std     = noise_scale * max_r   # scale noise to molecule size

        best_result   = None
        best_residual = np.inf

        for trial in range(n_trials):
            # Perturb point positions slightly
            jitter         = np.random.normal(0, noise_std, size=points.shape)
            points_jittered = points + jitter

            try:
                center, radii, rotation = self.fit_geometric_ellipsoid_regularized(
                    points_jittered,
                    regularization=center_weight,
                    center_weight=center_weight
                )

                # Reject degenerate centres
                if self._center_is_degenerate(center, points, tolerance_factor):
                    continue

                # Evaluate quality on ORIGINAL points
                self._store_ellipsoid(center, radii, rotation)
                residual = self._ellipsoid_residual(points)

                if residual < best_residual:
                    best_residual = residual
                    best_result   = (center, radii, rotation)

            except Exception:
                continue

        if best_result is None:
            raise RuntimeError(f"All {n_trials} perturbation trials failed.")

        return best_result


    def _ellipsoid_residual(self, points):
        """
        Computes mean squared algebraic residual on a set of points
        using the currently stored ellipsoid (A, center).
        """
        residuals = [
            (p - self.center).T @ self.A @ (p - self.center) - 1
            for p in points
        ]
        return np.mean(np.square(residuals))


    ###     Strategy 4
    def fallback_algebraic_ellipsoid(self, points):
        """
        Fits an ellipsoid using direct algebraic least squares.
        Solves the linearised form: [x² y² z² xy xz yz x y z] · p = 1
        for each point, then recovers center, radii and rotation.
        No optimisation needed — just a linear system solve.
        Falls back to PCA if the matrix is not positive definite.
        """
        N = len(points)
        x, y, z = points[:, 0], points[:, 1], points[:, 2]

        # Build design matrix: each row is one point's algebraic features
        D = np.column_stack([
            x**2, y**2, z**2,      # quadratic terms
            x*y,  x*z,  y*z,       # cross terms
            x,    y,    z,          # linear terms (allow centre offset)
            np.ones(N)              # constant
        ])

        # Solve least squares: D @ p ≈ 0 via SVD (constrained form)
        # Use the eigenvector of D^T D corresponding to the smallest eigenvalue
        _, _, Vt = np.linalg.svd(D)
        p = Vt[-1]   # coefficients [a, b, c, d, e, f, g, h, i, j]

        a, b, c, d, e, f, g, h, i, j = p

        # Assemble the 4x4 algebraic matrix
        M = np.array([
            [a,   d/2, e/2, g/2],
            [d/2, b,   f/2, h/2],
            [e/2, f/2, c,   i/2],
            [g/2, h/2, i/2, j  ]
        ])

        # Extract 3x3 shape matrix and linear part
        M33 = M[:3, :3]
        m   = M[:3,  3]

        # Check positive definiteness before proceeding
        evals33 = np.linalg.eigvalsh(M33)
        if np.any(evals33 <= 0):
            raise ValueError("Algebraic fit: M33 not positive definite.")

        # Recover center: c = -M33^{-1} m
        M33_inv = np.linalg.inv(M33)
        center  = -M33_inv @ m

        # Recover shape at centre: A = M33 / (m^T M33^{-1} m - j)
        denom = m @ M33_inv @ m - j
        if denom <= 0:
            warnings.warn("Algebraic fit: degenerate denominator. Using PCA fallback.")
            center   = np.mean(points, axis=0)
            cov      = np.cov(points - center, rowvar=False)
            eigvals, eigvecs = np.linalg.eigh(cov)
            radii    = np.sqrt(eigvals)
            self._store_ellipsoid(center, radii, eigvecs)
            return center, radii, eigvecs

        A = M33 / denom

        # Eigendecompose to get radii and rotation
        evals, evecs = np.linalg.eigh(A)
        if np.any(evals <= 0):
            warnings.warn("Algebraic fit: A not positive definite. Using PCA fallback.")
            center   = np.mean(points, axis=0)
            cov      = np.cov(points - center, rowvar=False)
            eigvals, eigvecs = np.linalg.eigh(cov)
            radii    = np.sqrt(eigvals)
            self._store_ellipsoid(center, radii, eigvecs)
            return center, radii, eigvecs

        radii    = 1.0 / np.sqrt(evals)
        rotation = evecs
        self._store_ellipsoid(center, radii, rotation)
        return center, radii, rotation
    

    ###     STRATEGY 5
    def fallback_pca_ellipsoid(self, points):
        """
        PCA-based ellipsoid fallback. Computes the principal axes of the point cloud
        and scales each axis so the ellipsoid surface sits halfway between the raw
        1-sigma PCA spread and the furthest atom from the centroid. This ensures the
        ellipsoid is neither fully enclosing (too large) nor fully interior (too small),
        but passes through the middle of the atom cloud regardless of molecular size
        or shape — making it a reasonable geometric substitute when all optimisation
        strategies fail.
        """
        center  = np.mean(points, axis=0)
        cov     = np.cov(points - center, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(cov)

        radii_pca = np.sqrt(eigvals)   # 1-sigma PCA radii along each axis

        # Molecular radius: furthest atom from centroid
        mol_radius = np.max(np.linalg.norm(points - center, axis=1))

        # Scale each axis to sit halfway between PCA surface and furthest atom
        scale = 0.5 * (1.0 + mol_radius / radii_pca)
        radii = radii_pca * scale

        self._store_ellipsoid(center, radii, eigvecs)
        return center, radii, eigvecs
    
    # def fallback_pca_ellipsoid(self, points):
    #     center = np.mean(points, axis=0)
    #     cov = np.cov(points - center, rowvar=False)
    #     eigvals, eigvecs = np.linalg.eigh(cov)
    #     radii = np.sqrt(eigvals)          # 1-sigma spread along each axis, no inflation
    #     self._store_ellipsoid(center, radii, eigvecs)
    #     return center, radii, eigvecs
    
    ###
    # def fallback_pca_ellipsoid(self, points):
    #     print("HELLO I AM THE PCA FALLBACK")
    #     center = np.mean(points, axis=0)
    #     cov = np.cov(points - center, rowvar=False)
    #     eigvals, eigvecs = np.linalg.eigh(cov)
    #     radii = np.sqrt(eigvals) * np.sqrt(5.0)
    #     print(radii)
    #     return center, radii, eigvecs

    ###
    def fit_ellipsoid_safe(self, points, regularization=1e-5, tolerance_factor=2.0):
        """
        Orchestrates ellipsoid fitting with progressive fallbacks:

        1. Geometric fit (BFGS, standard regularization)
        2. Geometric fit (BFGS, strong regularization + centre-anchor penalty)
        3. PCA ellipsoid

        Returns: center, radii, rotation, strategy (str)
        """
        centroid = np.mean(points, axis=0)
        max_r    = np.max(np.linalg.norm(points - centroid, axis=1))

        def _is_degenerate(center):
            return self._center_is_degenerate(center, points, tolerance_factor)

        def _warn(msg):
            warnings.warn(msg)

        # ── Strategy 1: standard geometric fit ──────────────────────────────
        try:
            center, radii, rotation = self.fit_geometric_ellipsoid(
                points, regularization=regularization
            )
            if not _is_degenerate(center):
                self._store_ellipsoid(center, radii, rotation)
                return center, radii, rotation, "geometric"
            _warn(
                f"Geometric fit: center drift {np.linalg.norm(center - centroid):.2f} Å "
                f"exceeds threshold ({tolerance_factor} × {max_r:.2f} Å). "
                f"Trying regularized fit."
            )
        except Exception as e:
            _warn(f"Geometric fit failed ({e}). Trying regularized fit.")

        # ── Strategy 2: regularized fit with centre-anchor penalty ───────────
        try:
            center, radii, rotation = self.fit_geometric_ellipsoid_regularized(
                points, regularization=1e-2
            )
            if not _is_degenerate(center):
                self._store_ellipsoid(center, radii, rotation)
                return center, radii, rotation, "geometric_regularized"
            _warn(
                f"Regularized fit: center still degenerate "
                f"({np.linalg.norm(center - centroid):.2f} Å drift). "
                f"Falling back to PCA."
            )
        except Exception as e:
            _warn(f"Regularized fit failed ({e}). Falling back to PCA.")

        # ── Strategy 3: perturbation trials ─────────────────────────────────
        try:
            center, radii, rotation = self._fit_with_perturbation(
                points,
                n_trials=10,
                noise_scale=0.01,       # 1% of cloud radius — try 0.05 if needed
                center_weight=10.0,
                tolerance_factor=tolerance_factor
            )
            if not _is_degenerate(center):
                self._store_ellipsoid(center, radii, rotation)
                return center, radii, rotation, "geometric_perturbed"
            _warn("Perturbation trials: center still degenerate. Trying algebraic fit.")
        except Exception as e:
            _warn(f"Perturbation trials failed ({e}). Trying algebraic fit.")

        # ── Strategy 4: algebraic least squares ─────────────────────────────
        try:
            center, radii, rotation = self.fallback_algebraic_ellipsoid(points)
            if not _is_degenerate(center):
                self._store_ellipsoid(center, radii, rotation)
                return center, radii, rotation, "algebraic"
            _warn("Algebraic fit: center still degenerate. Falling back to PCA.")
        except Exception as e:
            _warn(f"Algebraic fit failed ({e}). Falling back to PCA.")

        # ── Strategy 5: PCA — last resort ────────────────────────────────────
        center, radii, rotation = self.fallback_pca_ellipsoid(points)
        self._store_ellipsoid(center, radii, rotation)
        _warn("PCA ellipsoid used as final fallback.")
        return center, radii, rotation, "pca"
     
    # ###
    # def _center_is_degenerate(self, center, points, tolerance_factor=2.0):
    #     """
    #     Returns True if the fitted center is suspiciously far from the point cloud.
    #     Threshold: tolerance_factor * max distance from centroid to any atom.
    #     """
    #     centroid = np.mean(points, axis=0)
    #     max_atom_radius = np.max(np.linalg.norm(points - centroid, axis=1))
    #     center_drift = np.linalg.norm(center - centroid)
    #     return center_drift > tolerance_factor * max_atom_radius

    # ###
    # def fit_ellipsoid_safe(self, points, regularization=1e-5, tolerance_factor=2.0):
    #     """
    #     Wraps fit_geometric_ellipsoid with degenerate-center detection.
    #     Falls back to PCA ellipsoid if the fitted center lies outside
    #     the expected region of the point cloud.

    #     Returns: center, radii, rotation, used_fallback (bool)
    #     """
    #     # --- Attempt geometric fit ---
    #     try:
    #         center, radii, rotation = self.fit_geometric_ellipsoid(
    #             points, regularization=regularization
    #         )
    #     except Exception as e:
    #         warnings.warn(f"fit_geometric_ellipsoid raised {e}. Using PCA fallback.")
    #         center, radii, rotation = self.fallback_pca_ellipsoid(points)
    #         return center, radii, rotation, True

    #     # --- Degenerate center check ---
    #     if self._center_is_degenerate(center, points, tolerance_factor):
    #         centroid = np.mean(points, axis=0)
    #         max_r    = np.max(np.linalg.norm(points - centroid, axis=1))
    #         drift    = np.linalg.norm(center - centroid)
    #         warnings.warn(
    #             f"Degenerate ellipsoid detected: center is {drift:.2f} Å from centroid "
    #             f"(max atom radius {max_r:.2f} Å, threshold factor {tolerance_factor}). "
    #             f"Falling back to PCA ellipsoid."
    #         )
    #         center, radii, rotation = self.fallback_pca_ellipsoid(points)
    #         return center, radii, rotation, True

    #     return center, radii, rotation, False 

    # @staticmethod
    # def fit_boundary(points):
    #     # Approximate bounding ellipsoid using PCA
    #     center = np.mean(points, axis=0)
    #     cov = np.cov(points - center, rowvar=False)
    #     eigvals, eigvecs = np.linalg.eigh(cov)
    #     radii = np.sqrt(eigvals) * np.sqrt(5.0)  # scaling factor for coverage
    #     return Ellipsoid(center, radii, eigvecs)

    # ###
    # def fallback_pca_ellipsoid(self, points):
    #     center = np.mean(points, axis=0)
    #     cov = np.cov(points - center, rowvar=False)
    #     eigvals, eigvecs = np.linalg.eigh(cov)
    #     radii = np.sqrt(eigvals) * np.sqrt(5.0)
    #     return center, radii, eigvecs

    # ###
    # def fit_geometric_ellipsoid(self, points, regularization=1e-5):
    #     """
    #     Fits an ellipsoid by minimizing geometric least squares error:
    #     E = sum((x_i - c)^T A (x_i - c) - 1)^2
    #     Returns: center, radii, rotation
    #     """
    #     N, d = points.shape
    #     assert d == 3, "Only 3D data supported"

    #     # Initial guesses
    #     center0 = np.mean(points, axis=0)
    #     cov = np.cov(points - center0, rowvar=False)
    #     A0 = np.linalg.inv(cov + np.eye(3) * regularization)

    #     # Flatten symmetric matrix A to 6 unique elements
    #     def pack_params(A, c):
    #         return np.hstack([A[np.triu_indices(3)], c])

    #     def unpack_params(params):
    #         A = np.zeros((3, 3))
    #         A[np.triu_indices(3)] = params[:6]
    #         A = A + A.T - np.diag(np.diag(A))
    #         c = params[6:]
    #         return A, c

    #     def loss(params):
    #         A, c = unpack_params(params)
    #         residuals = [(p - c).T @ A @ (p - c) - 1 for p in points]
    #         return np.sum(np.square(residuals)) + regularization * np.linalg.norm(A)

    #     init_params = pack_params(A0, center0)
    #     result = minimize(loss, init_params, method='BFGS')

    #     A_fit, c_fit = unpack_params(result.x)

    #     # Diagonalize A to extract radii and rotation
    #     evals, evecs = np.linalg.eigh(A_fit)
    #     if np.any(evals <= 0):
    #         warnings.warn(f"fit_geometric_ellipsoid failed. Using PCA fallback.")
    #         c_fit, radii, rotation = self.fallback_pca_ellipsoid(points)
    #         # raise ValueError("Fitted ellipsoid matrix is not positive definite.")
    #     else:
    #         # Adjust radii and rotation
    #         radii = 1.0 / np.sqrt(evals)
    #         rotation = evecs

    #     ##  Store ellipsoid parameters
    #     self.center = c_fit
    #     self.radii = radii
    #     self.rotation = rotation

    #     self.compute_quadratic_form()

    #     return c_fit, radii, rotation



    #---------------------------------------------------#
    #####       POINT CLASSIFICATION METHODS        #####

    def is_inside(self, point):
        """
        Check if a point is inside the ellipsoid.
        :param point: 3D point as a numpy array
        """
        x = point - self.center
        return x @ self.A @ x <= 1.0
    
    ###
    def plot_with_atoms(self, 
                        molecule, 
                        labels=None, 
                        save_path=None, 
                        dpi=300, 
                        show=True, 
                        plot_ellipsoid=True, 
                        color_all_atoms_same = False):
        """
        Plot molecule atoms, bonds and fitted ellipsoid.

        Parameters
        ----------
        molecule : Molecule3D
            Molecule to visualize.

        labels : array-like, optional
            Labels used to color atoms (e.g. cluster labels).

        save_path : str, optional
            If provided, save figure to this path.

        dpi : int, optional
            Resolution used when saving.

        show : bool, optional
            Whether to display the figure. Set False when processing large libraries.
        """

        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")

        ##      Atoms
        relevant_atoms = molecule.get_relevant_atoms()
        atom_coords = np.array([atom.get_position() for atom in relevant_atoms])

        xs, ys, zs = atom_coords[:, 0], atom_coords[:, 1], atom_coords[:, 2]

        #   Define color coding clusters
        outside_idx = [k for k, atom in enumerate(relevant_atoms) if atom.get_classification() == "outside"]
        inside_idx = [k for k, atom in enumerate(relevant_atoms) if atom.get_classification() != "outside"]

        noise_idx = [k for k in outside_idx if relevant_atoms[k].get_cluster_label() == -1]
        clustered_idx = [k for k in outside_idx if relevant_atoms[k].get_cluster_label() != -1]

        gray_idx = inside_idx + noise_idx

        if color_all_atoms_same:
            ax.scatter(xs, ys, zs, color="lightgray", s=40, alpha=0.7)

        else:
            if gray_idx:
                ax.scatter(xs[gray_idx], ys[gray_idx], zs[gray_idx], color="lightgray", s=40, alpha=0.5)

            if clustered_idx:
                if labels is not None:
                    clustered_labels = np.asarray(labels)[clustered_idx]
                    unique_labels = sorted(set(clustered_labels))

                    label_to_idx = {label: i for i, label in enumerate(unique_labels)}
                    color_idx = np.array([label_to_idx[label] for label in clustered_labels])

                    cmap = plt.get_cmap("turbo", max(len(unique_labels), 1))

                    scatter = ax.scatter(
                        xs[clustered_idx], ys[clustered_idx], zs[clustered_idx],
                        c=color_idx, cmap=cmap, s=70
                    )

                    cbar = plt.colorbar(scatter, ax=ax, pad=0.1, ticks=range(len(unique_labels)))
                    cbar.ax.set_yticklabels([str(label) for label in unique_labels])
                    cbar.set_label("Cluster Label")

                else:
                    ax.scatter(
                        xs[clustered_idx], ys[clustered_idx], zs[clustered_idx],
                        color="blue", s=70
                    )

        # outside_idx = [k for k, atom in enumerate(relevant_atoms) if atom.get_classification() == "outside"]
        # inside_idx = [k for k, atom in enumerate(relevant_atoms) if atom.get_classification() != "outside"]

        # if color_all_atoms_same:
        #     ax.scatter(xs, ys, zs, color="lightgray", s=40, alpha=0.7)

        # elif inside_idx:
        #     ax.scatter(xs[inside_idx], ys[inside_idx], zs[inside_idx], color="lightgray", s=40, alpha=0.5)

        # if not color_all_atoms_same and outside_idx:
        #     if labels is not None:
        #         outside_labels = np.asarray(labels)[outside_idx]
        #         unique_labels = sorted(set(outside_labels))
        #         label_to_idx = {label: i for i, label in enumerate(unique_labels)}
        #         color_idx = np.array([label_to_idx[label] for label in outside_labels])
        #         cmap = plt.get_cmap("turbo", max(len(unique_labels), 1))

        #         scatter = ax.scatter(
        #             xs[outside_idx], ys[outside_idx], zs[outside_idx],
        #             c=color_idx, cmap=cmap, s=70
        #         )

        #         cbar = plt.colorbar(scatter, ax=ax, pad=0.1, ticks=range(len(unique_labels)))
        #         cbar.ax.set_yticklabels([str(label) for label in unique_labels])
        #         cbar.set_label("Cluster Label")

        #     else:
        #         ax.scatter(
        #             xs[outside_idx], ys[outside_idx], zs[outside_idx],
        #             color="lightgray", s=70
        #         )


        # Bonds
        bonds = molecule.get_relevant_bond_indices()

        if bonds:
            for i, j in bonds:
                atom1 = molecule.get_atom_by_local_index(i)
                atom2 = molecule.get_atom_by_local_index(j)

                if atom1 is None or atom2 is None:
                    continue

                p1 = np.asarray(atom1.get_position())
                p2 = np.asarray(atom2.get_position())

                ax.plot(
                    [p1[0], p2[0]],
                    [p1[1], p2[1]],
                    [p1[2], p2[2]],
                    color="black",
                    linewidth=1
                )

        # Ellipsoid
        if plot_ellipsoid:
            u = np.linspace(0, 2 * np.pi, 50)
            v = np.linspace(0, np.pi, 25)

            x = self.radii[0] * np.outer(np.cos(u), np.sin(v))
            y = self.radii[1] * np.outer(np.sin(u), np.sin(v))
            z = self.radii[2] * np.outer(np.ones_like(u), np.cos(v))

            ellipsoid = np.stack((x, y, z), axis=-1)

            for i in range(ellipsoid.shape[0]):
                for j in range(ellipsoid.shape[1]):
                    ellipsoid[i, j] = self.rotation @ ellipsoid[i, j] + self.center

            ax.plot_surface(
                ellipsoid[:, :, 0], ellipsoid[:, :, 1], ellipsoid[:, :, 2],
                rstride=2, cstride=2, color="lightgrey", alpha=0.3, linewidth=0
            )

        # Formatting
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

        plt.title("Atoms and Fitted Ellipsoid")

        try:
            from aux_plotting import set_axes_equal
            set_axes_equal(ax)
        except Exception:
            pass

        plt.tight_layout()

        # Save
        if save_path is not None:
            output_dir = os.path.dirname(save_path)

            if output_dir:
                os.makedirs(output_dir, exist_ok=True)

            plt.savefig(save_path, dpi=dpi, bbox_inches="tight")

        # Display / cleanup
        if show:
            plt.show()
        else:
            plt.close(fig)
