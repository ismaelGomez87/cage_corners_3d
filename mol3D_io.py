# File: io.py
from rdkit import Chem
import os


def load_sdf(filepath, removeHs=False, sanitize=False):
    supplier = Chem.SDMolSupplier(
        str(filepath),
        removeHs=removeHs,
        sanitize=sanitize
    )

    return [mol for mol in supplier if mol is not None]

def list_sdf_files(folder):
    """
    Returns a list of all .sdf files in the given folder.
    """
    return [f for f in os.listdir(folder) if f.lower().endswith(".sdf")]


def set_axes_equal(ax):
    """
    Make axes of 3D plot have equal scale so that spheres appear as spheres.
    """
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    y_range = abs(y_limits[1] - y_limits[0])
    z_range = abs(z_limits[1] - z_limits[0])

    x_middle = sum(x_limits) / 2
    y_middle = sum(y_limits) / 2
    z_middle = sum(z_limits) / 2

    plot_radius = 0.5 * max([x_range, y_range, z_range])

    ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
    ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
    ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])
