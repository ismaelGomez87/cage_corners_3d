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

# License

This project is licensed under the **PolyForm Noncommercial License 1.0.0**.

---
# PolyForm Noncommercial License 1.0.0

<https://polyformproject.org/licenses/noncommercial/1.0.0>

## Acceptance

In order to get any license under these terms, you must agree
to them as both strict obligations and conditions to all
your licenses.

## Copyright License

The licensor grants you a copyright license for the
software to do everything you might do with the software
that would otherwise infringe the licensor's copyright
in it for any permitted purpose.  However, you may
only distribute the software according to [Distribution
License](#distribution-license) and make changes or new works
based on the software according to [Changes and New Works
License](#changes-and-new-works-license).

## Distribution License

The licensor grants you an additional copyright license
to distribute copies of the software.  Your license
to distribute covers distributing the software with
changes and new works permitted by [Changes and New Works
License](#changes-and-new-works-license).

## Notices

You must ensure that anyone who gets a copy of any part of
the software from you also gets a copy of these terms or the
URL for them above, as well as copies of any plain-text lines
beginning with `Required Notice:` that the licensor provided
with the software.  For example:

> Required Notice: Copyright Yoyodyne, Inc. (http://example.com)

## Changes and New Works License

The licensor grants you an additional copyright license to
make changes and new works based on the software for any
permitted purpose.

## Patent License

The licensor grants you a patent license for the software that
covers patent claims the licensor can license, or becomes able
to license, that you would infringe by using the software.

## Noncommercial Purposes

Any noncommercial purpose is a permitted purpose.

## Personal Uses

Personal use for research, experiment, and testing for
the benefit of public knowledge, personal study, private
entertainment, hobby projects, amateur pursuits, or religious
observance, without any anticipated commercial application,
is use for a permitted purpose.

## Noncommercial Organizations

Use by any charitable organization, educational institution,
public research organization, public safety or health
organization, environmental protection organization,
or government institution is use for a permitted purpose
regardless of the source of funding or obligations resulting
from the funding.

## Fair Use

You may have "fair use" rights for the software under the
law. These terms do not limit them.

## No Other Rights

These terms do not allow you to sublicense or transfer any of
your licenses to anyone else, or prevent the licensor from
granting licenses to anyone else.  These terms do not imply
any other licenses.

## Patent Defense

If you make any written claim that the software infringes or
contributes to infringement of any patent, your patent license
for the software granted under these terms ends immediately. If
your company makes such a claim, your patent license ends
immediately for work on behalf of your company.

## Violations

The first time you are notified in writing that you have
violated any of these terms, or done anything with the software
not covered by your licenses, your licenses can nonetheless
continue if you come into full compliance with these terms,
and take practical steps to correct past violations, within
32 days of receiving notice.  Otherwise, all your licenses
end immediately.

## No Liability

***As far as the law allows, the software comes as is, without
any warranty or condition, and the licensor will not be liable
to you for any damages arising out of these terms or the use
or nature of the software, under any kind of legal claim.***

## Definitions

The **licensor** is the individual or entity offering these
terms, and the **software** is the software the licensor makes
available under these terms.

**You** refers to the individual or entity agreeing to these
terms.

**Your company** is any legal entity, sole proprietorship,
or other kind of organization that you work for, plus all
organizations that have control over, are under the control of,
or are under common control with that organization.  **Control**
means ownership of substantially all the assets of an entity,
or the power to direct its management and policies by vote,
contract, or otherwise.  Control can be direct or indirect.

**Your licenses** are all the licenses granted to you for the
software under these terms.

**Use** means anything you do with the software requiring one
of your licenses.


---

## Ethical Use Addendum

In addition to the terms of the PolyForm Noncommercial License above, this
software may not be used, in whole or in part, for:
- the design, development, or deployment of weapons systems;
- mass surveillance or activities that violate internationally recognized
  human rights;
- any other application the authors determine, at their discretion, to be
  inconsistent with the above.

This addendum is a supplementary statement of intent by the authors and
has not been reviewed by legal counsel; it is not a substitute for the
license terms above, which remain the governing legal document. Questions
about a specific intended use, including commercial licensing requests,
are welcome at ismael.gomez@cunef.edu.
