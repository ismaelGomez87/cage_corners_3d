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
re-clustering correction (Stage 1: split correction, Stage 2: weak-cluster
correction) to repair over-fragmented or spuriously weak corner clusters.
The output is a per-structure corner count plus a set of shape descriptors
(elongation, corner composition and homogeneity, corner weight,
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

Both entry points are run directly from the command line — no separate
script needs to be written to use them.

### Single-molecule processing

```bash
python main.py data/Cage_molecules_shape_50/100983420_belt_triangle.sdf
```

This prints the full descriptor table for the molecule (corner count,
elongation, corner cardinality, corner weight, internal/external
distances, etc.) and, by default, saves the fitted-ellipsoid and
persistence-score plots to `results/ellipsoid_figs/`.

Useful flags:
- `--eps <value>` — manual DBSCAN `eps` (omit to auto-determine from the
  molecule's radius)
- `--strategy {euclidean,spherical}` — clustering strategy (default:
  `euclidean`)
- `--no-advanced-clustering` — skip the Stage 1/2 corrections, leaving raw
  DBSCAN clusters (useful for baseline/before-after comparisons)
- `--no-plots` — skip figure generation
- `--report {full,compact,none}` — verbosity of the correction report

Run `python main.py --help` for the full list.

### Full-library processing

```bash
python mol3D_library.py --folder data/porosity_cod2_10k/ --porosity path/to/porosity.csv
```

Processes every SDF file in `--folder`, writing one row of descriptors per
structure to `molecular_descriptors.csv` in that same folder (and, if any
structures fail, a `molecular_descriptors_failed.csv` listing each failed
filename with its error). Passing `--porosity` (a CSV with an LCD column)
sets each molecule's DBSCAN `eps` from its LCD/2 where a match is found,
falling back to `--eps`/auto-radius otherwise.

Useful flags:
- `--clustering_strategy {euclidean,spherical}`
- `--use_persistence` / `--no_persistence`
- `--no-advanced-clustering` — same Stage 1/2 skip as above, for
  library-scale baselines
- `--AC-report {full,compact,none}`
- `--warnings {show,hide,file}`

Run `python mol3D_library.py --help` for the full list.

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
