import numpy as np

class AtomPersistence:
    def __init__(self, alpha_values=None):
        self.alpha_values = list(alpha_values) if alpha_values is not None else None

        self.ellipsoid_radius = None
        self.radial_excess = None

        self.steps = 0
        self.alpha_max = 1.0
        self.score = 0.0

        self.is_persistent_outside = False

    def reset(self, alpha_values=None):
        if alpha_values is not None:
            self.alpha_values = list(alpha_values)

        self.ellipsoid_radius = None
        self.radial_excess = None
        self.steps = 0
        self.alpha_max = 1.0
        self.score = 0.0
        self.is_persistent_outside = False

    def compute(self, atom_position, ellipsoid, alpha_values=None, mode="discrete"):
        if alpha_values is not None:
            self.alpha_values = list(alpha_values)

        x = atom_position - ellipsoid.center
        rho = np.sqrt(x.T @ ellipsoid.A @ x)

        self.ellipsoid_radius = float(rho)
        self.radial_excess = float(rho - 1.0)

        if mode == "continuous":
            self.steps = 0
            self.alpha_max = max(1.0, float(rho))
            self.score = max(0.0, float(rho - 1.0))
            self.is_persistent_outside = rho > 1.0
            return self

        if mode != "discrete":
            raise ValueError(f"Unknown persistence mode: {mode}")

        if self.alpha_values is None:
            self.alpha_values = [1.00, 1.02, 1.04, 1.06, 1.08, 1.10]

        steps = 0
        alpha_max = 1.0

        for alpha in self.alpha_values:
            if rho > alpha:
                steps += 1
                alpha_max = alpha
            else:
                break

        self.steps = steps
        self.alpha_max = float(alpha_max)
        self.score = steps / len(self.alpha_values) if len(self.alpha_values) > 0 else 0.0
        self.is_persistent_outside = steps > 0

        return self