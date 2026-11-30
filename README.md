# cage_corners_3d

Automated corner detection and shape characterization for molecular cages,
directly from atomic coordinates — no reference polyhedron or prior
knowledge of the cage's topology required.

This repository accompanies:

> Gómez García, I.; Prieto-Martínez, L. F. "Automated Corner Detection for
> Shape Characterization of Molecular Cages." *J. Chem. Inf. Model.*
> (submitted).

## Overview

The pipeline fits a minimum-error ellipsoid to a cage's atoms, scores each
atom's interior/exterior classification under controlled inflation of that
ellipsoid (a persistence-based robustness score), and applies a two-stage
re-clustering correction to repair over-fragmented or spuriously weak
corner clusters. The output is a per-structure corner count plus a set of
shape descriptors (elongation, corner composition and homogeneity,
internal/external protrusion distances).

## Installation

```bash
git clone https://github.com/ismaelGomez87/cage_corners_3d.git
cd cage_corners_3d
pip install -r requirements.txt   # or your pinned environment file
```

Key dependencies: NumPy, SciPy, scikit-learn, pandas, RDKit, Open Babel,
gemmi, Matplotlib.

## Usage

### Single-molecule processing

```python
from mol3D_io import load_structure
from mol3D_geometry import fit_ellipsoid
from mol3D_clustering import detect_corners
from mol3D_descriptors import compute_descriptors

# Load a single structure (SDF, CIF, or other supported format)
molecule = load_structure("data/example_structure.sdf")

# Fit the minimum-error ellipsoid and detect corners
ellipsoid = fit_ellipsoid(molecule)
corners = detect_corners(molecule, ellipsoid)

# Compute the full set of shape descriptors for this structure
descriptors = compute_descriptors(molecule, corners, ellipsoid)
print(descriptors)
```

### Full-library processing

```python
from mol3D_library import process_library

# Run the full pipeline over every structure in a directory of SDF files,
# writing one row of descriptors per structure to the output table
results = process_library(
    input_dir="data/porosity_cod2_10k/",
    output_csv="descriptors_output.csv",
)
```

See `main.py` for the command-line entry point used to reproduce the
repository-scale results reported in the paper.

## Data

- `data/Cage_molecules_shape_50/` — the 53-structure manually annotated
  validation set (SDF files + corner-count ground truth).
- `data/porosity_cod2_10k/` — the 10,821 candidate structures mined from
  the Crystallography Open Database, of which 8,909 were confirmed to be
  intrinsically porous (see the paper's Supporting Information for the
  full mining and filtering procedure).

Raw and summary descriptor values (shape and porosity) for the full
repository are provided separately as Supporting Information to the
paper (`SI - Manual Annotation and Summary Statistics.xlsx`).

## Citation

If you use this code or data, please cite the paper above and/or this
repository's archived release:

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24689437.svg)](https://doi.org/10.5281/zenodo.24689437)

## License

[Add your chosen license here, e.g. MIT]
