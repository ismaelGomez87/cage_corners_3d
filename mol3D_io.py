# File: io.py
from rdkit import Chem
import os

# def load_sdf(filepath):
#     supplier = Chem.SDMolSupplier(filepath, removeHs=False)
#     mols = [mol for mol in supplier if mol is not None]
#     return mols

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
