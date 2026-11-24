import os
import re
import pandas as pd
import warnings
import logging

from rdkit import RDLogger

from mol3D_io import list_sdf_files, load_sdf
from mol3D_molecule import Molecule3D

class MolecularLibrary:

    ###     CLASS CONSTRUCTOR
    def __init__(self, folder_path, clustering_strategy="euclidean",
                use_persistence=None, persistence_params=None,
                path_df_porosity=None, default_eps=None, default_min_samples=1,
                report_mode = "full", apply_advanced_clustering=True):

        ###     Storage information
        self.folder = folder_path
        self.results = []

        ###     Persistence parameters
        self.use_persistence = use_persistence if use_persistence is not None else True

        if persistence_params is not None:
            self.persistence_params = persistence_params
        else:
            self.persistence_params = {
                "alpha_values": [1.00, 1.02, 1.04, 1.06, 1.08, 1.10],
                "only_current_outside": True,
                "mode": "discrete"
            }

        ###     Default eps
        self.default_eps         = default_eps          # None → auto (mol radius)
        self.default_min_samples = default_min_samples

        ###     Porosity data
        self.df_porosity = None
        if path_df_porosity is not None:
            self.df_porosity = pd.read_csv(path_df_porosity)
            self._add_clean_names_to_porosity_df()

        ###     Clustering parameters
        self.clustering_strategy = clustering_strategy

        self.report_mode = report_mode                                  # Report mode for the advanced clustering
        self.apply_advanced_clustering  = apply_advanced_clustering
    #----    
    
    #-------------------------------------------#
    #####       NAME CLEANING METHODS       #####
    #-------------------------------------------#


    ###
    def _add_clean_names_to_porosity_df(self):
        """
        Add clean_name column to porosity dataframe.
        (unchanged)
        """
        if self.df_porosity is None:
            return
        if "molecule" not in self.df_porosity.columns:
            raise ValueError("Porosity dataframe must contain a 'molecule' column.")
        self.df_porosity["clean_name"] = self.df_porosity["molecule"].apply(
            self._clean_molecule_name
        )

    ###
    _ID_PATTERN = re.compile(r"\d+(?:_\d+)?")

    def _clean_molecule_name(self, name):
        """
        Extract the canonical molecule ID (with an optional '_<variant>' suffix)
        from a molecule identifier string.

        Handles both naming conventions seen historically in this dataset:
            '7201487_0'                                -> '7201487_0'
            'Triangle100983420'                        -> '100983420'
        Also tolerant of stray paths/extensions, in case this is ever called
        on something other than a raw SDF title:
            '/path/to/7201487_0_tetrahedron_wide.sdf'  -> '7201487_0'

        Falls back to the raw (path/ext-stripped) string if no digits are
        found, so unexpected formats don't silently disappear.
        """
        name = str(name).strip()
        name = os.path.basename(name)
        name = os.path.splitext(name)[0]
        match = self._ID_PATTERN.search(name)
        return match.group() if match else name

    ###
    def _read_sdf_title(self, sdf_path):
        """
        Read the internal molecule identifier (first line) from an SDF file.

        This is the title written into the file itself, independent of the
        filename on disk — so renaming files for bookkeeping/organization
        purposes has no effect on molecule identification downstream.
        """
        with open(sdf_path, "r", encoding="utf-8", errors="ignore") as f:
            first_line = f.readline()
        return first_line.strip()



    #-------------------------------------------#
    #####       MAIN ALGORITHM METHODS      #####
    #-------------------------------------------#


    def _get_clustering_params_from_porosity(self, sdf_name):
        """
        Resolve clustering parameters with the following precedence:
            1. Porosity LCD/2 if the molecule is found in the porosity data.
            2. User-provided default_eps (from CLI --eps) if no porosity match.
            3. Empty eps → ClusterCollection.build() auto-computes from
            molecular radius.
        """
        fallback_params = {"min_samples": self.default_min_samples}
        if self.default_eps is not None:
            fallback_params["eps"] = self.default_eps

        if self.df_porosity is None:
            return fallback_params

        sdf_path = sdf_name
        if not os.path.isabs(sdf_path) and not os.path.dirname(sdf_path):
            sdf_path = os.path.join(self.folder, sdf_name)
        if not os.path.isfile(sdf_path):
            raise FileNotFoundError(
                f"Could not locate SDF file '{sdf_name}' — tried '{sdf_path}'. "
                f"Check that self.folder is set correctly (currently: {self.folder!r})."
            )

        title      = self._read_sdf_title(sdf_path)
        clean_name = self._clean_molecule_name(title)
        row        = self.df_porosity[self.df_porosity["clean_name"] == clean_name]
        if row.empty:
            return fallback_params

        lcd = row.iloc[0]["LCD"]
        if pd.isna(lcd):
            return fallback_params

        return {"eps": float(lcd) / 2.0, "min_samples": self.default_min_samples}


    ###
    def _ensure_iterable_mols(self, mols):
        if mols is None:
            return []

        if isinstance(mols, list):
            return mols

        return [mols]

    # def process_library(self):
    #     """
    #     MAIN METHOD FOR THIS CLASS

    #     """
    #     sdf_files = list_sdf_files(self.folder)

    #     ###     Iterate over molecules
    #     counter = 0
    #     for fname in sdf_files:

    #         if counter%1000 == 0:
    #             print(f"Processed {counter} molecules")
    #         counter += 1

    #         # print(f"Processing {fname}...")


    #         ##      Load single molecule with failsafe
    #         mols = load_sdf(os.path.join(self.folder, fname))
    #         mols = self._ensure_iterable_mols(mols)
            
    #         if not mols:
    #             continue
    #         mol = mols[0]
    #         mol3d = Molecule3D(mol)                     #   Molecule object

    #         ##      Corner detection algorithm
    #         clustering_params = self._get_clustering_params_from_porosity(fname)

    #         ellipsoid = mol3d.detect_corners(clustering_strategy = self.get_clustering_strategy(),
    #                                          clustering_params=clustering_params,
    #                                          use_persistence=self.get_use_persistence(),
    #                                          persistence_params = self.get_persistence_params(),
    #                                          report_mode=self.report_mode, 
    #                                          apply_advanced_clustering=self.apply_advanced_clustering)

    #         if ellipsoid is None:
    #             print(f"Ellipsoid fitting failed for {fname}, skipping.")
    #             continue

    #         ##      Descriptor calculation and row construction
    #         descriptors = mol3d.descriptors
    #         entry = {
    #             "molecule": fname[:-4],
    #             "corners": descriptors.number_of_corners(),
    #             "elongation_1_3": descriptors.molecular_elongation(ellipsoid),
    #             "elongation_1_2": descriptors.molecular_elongation_flat(ellipsoid),
    #             "corner_cardinality_max": descriptors.corner_cardinality_max(),
    #             "corner_cardinality_avg": descriptors.corner_cardinality_avg(),
    #             "corner_weight_max": descriptors.corner_weight_max(),
    #             "corner_weight_avg": descriptors.corner_weight_avg(),
    #             "relative_corner_weight": descriptors.relative_corner_weight(),
    #             "max_internal_distance": descriptors.max_internal_distance(),
    #             "max_external_distance": descriptors.max_external_distance(),
    #             "internal_external_ratio": descriptors.external_internal_distance_ratio(),
    #             "corner_atom_count_variance": descriptors.corner_atom_count_variance(),
    #             "corner_mass_variance": descriptors.corner_mass_variance()
    #         }
    #         self.results.append(entry)

    #     ###     Tabular data storage
    #     df = pd.DataFrame(self.results)
    #     df.to_csv(os.path.join(self.folder, "molecular_descriptors.csv"), index=False)
    #     return df
    
    def process_library(self):
        """
        MAIN METHOD FOR THIS CLASS
        """
        sdf_files = list_sdf_files(self.folder)

        ###     Iterate over molecules
        counter = 0
        self.failed = []   # <-- NEW: collect (filename, reason) for anything that crashes

        for fname in sdf_files:

            if counter % 1000 == 0:
                print(f"Processed {counter} molecules")
            counter += 1

            ##      Load single molecule with failsafe
            mols = load_sdf(os.path.join(self.folder, fname))
            mols = self._ensure_iterable_mols(mols)

            if not mols:
                continue
            mol = mols[0]

            ###     Main execution, protected against RDKit failure modes
            try:
                mol3d = Molecule3D(mol)                     #   Molecule object

                ##      Corner detection algorithm
                clustering_params = self._get_clustering_params_from_porosity(fname)

                ellipsoid = mol3d.detect_corners(clustering_strategy=self.get_clustering_strategy(),
                                                clustering_params=clustering_params,
                                                use_persistence=self.get_use_persistence(),
                                                persistence_params=self.get_persistence_params(),
                                                report_mode=self.report_mode,
                                                apply_advanced_clustering=self.apply_advanced_clustering)

                if ellipsoid is None:
                    print(f"Ellipsoid fitting failed for {fname}, skipping.")
                    self.failed.append((fname, "ellipsoid fitting returned None"))
                    continue

                ##      Descriptor calculation and row construction
                descriptors = mol3d.descriptors
                entry = {
                    "molecule": fname[:-4],
                    "corners": descriptors.number_of_corners(),
                    "elongation_1_3": descriptors.molecular_elongation(ellipsoid),
                    "elongation_1_2": descriptors.molecular_elongation_flat(ellipsoid),
                    "corner_cardinality_max": descriptors.corner_cardinality_max(),
                    "corner_cardinality_avg": descriptors.corner_cardinality_avg(),
                    "corner_weight_max": descriptors.corner_weight_max(),
                    "corner_weight_avg": descriptors.corner_weight_avg(),
                    "relative_corner_weight": descriptors.relative_corner_weight(),
                    "max_internal_distance": descriptors.max_internal_distance(),
                    "max_external_distance": descriptors.max_external_distance(),
                    "internal_external_ratio": descriptors.external_internal_distance_ratio(),
                    "corner_atom_count_variance": descriptors.corner_atom_count_variance(),
                    "corner_mass_variance": descriptors.corner_mass_variance()
                }
                self.results.append(entry)

            except Exception as e:
                # Catches the RDKit "Maximum BFS search size exceeded" case (and
                # anything else pathological) without losing the rest of the run.
                print(f"[SKIP] {fname}: {e}")
                self.failed.append((fname, str(e)))
                continue

        ###     Tabular data storage
        df = pd.DataFrame(self.results)
        df.to_csv(os.path.join(self.folder, "molecular_descriptors.csv"), index=False)

        # --- NEW: write out the failure list alongside the results, so the
        # "harder to characterize" count for the paper comes straight from this run
        if self.failed:
            failed_df = pd.DataFrame(self.failed, columns=["molecule", "reason"])
            failed_df.to_csv(os.path.join(self.folder, "molecular_descriptors_failed.csv"), index=False)
            print(f"\n{len(self.failed)} structure(s) failed and were skipped "
                f"(see molecular_descriptors_failed.csv).")

        return df

    #-------------------------------------#
    #####     GETTERS AND SETTERS     #####
    #-------------------------------------#

    ##      Persistence getters
    def get_use_persistence(self):
        return self.use_persistence

    def get_persistence_params(self):
        return self.persistence_params

    def get_persistence_alpha_values(self):
        return self.persistence_params.get("alpha_values")


    def get_persistence_only_current_outside(self):
        return self.persistence_params.get("only_current_outside")

    def get_persistence_mode(self):
        return self.persistence_params.get("mode")
    #---


    ##      Porosity data getters
    def get_porosity_df(self):
        return self.df_porosity

    def has_porosity_data(self):
        return self.df_porosity is not None
    #---
    
    ##      Clustering getters
    def get_clustering_strategy(self):
        return self.clustering_strategy
    


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Process an SDF molecular library and compute 3D shape descriptors."
    )

    parser.add_argument(
        "--folder",
        help="Path to folder containing SDF files."
    )

    parser.add_argument(
        "--porosity",
        type=str,
        default=None,
        help="Optional path to porosity CSV file containing LCD information."
    )

    parser.add_argument(
        "--clustering_strategy",
        type=str,
        default="euclidean",
        choices=["euclidean", "spherical"],
        help="Clustering strategy for external atoms."
    )

    parser.add_argument(
        "--use_persistence",
        action="store_true",
        help="Enable ellipsoid persistence calculation."
    )

    parser.add_argument(
        "--no_persistence",
        action="store_true",
        help="Disable ellipsoid persistence calculation."
    )

    parser.add_argument(
        "--alpha_values",
        type=float,
        nargs="+",
        default=[1.00, 1.02, 1.04, 1.06, 1.08, 1.10],
        help="Alpha values for ellipsoid persistence."
    )

    parser.add_argument(
        "--persistence_mode",
        type=str,
        default="discrete",
        choices=["discrete", "continuous"],
        help="Persistence computation mode."
    )

    parser.add_argument(
        "--only_current_outside",
        action="store_true",
        help="Compute persistence only for atoms currently classified as outside."
    )

    # Detect whether --eps was explicitly provided by comparing against argparse's
    # stored default. We change the default to None so we can distinguish
    # "user set eps" from "user didn't touch it".

    parser.add_argument(
        "--eps",
        type=float,
        default=None,
        help="Manual eps override for DBSCAN. Ignored if --porosity is given. "
            "If neither --porosity nor --eps is provided, eps is auto-computed "
            "from the molecular radius."
    )

    parser.add_argument(
        "--min_samples",
        type=int,
        default=1,
        help="DBSCAN min_samples."
    )

    parser.add_argument(
        "--no-advanced-clustering",
        action="store_true",
        help="Skip Stage 1 (split correction) and Stage 2 (weak cluster correction). "
            "Useful for baseline comparison — leaves raw DBSCAN clusters untouched."
    )

    parser.add_argument(
        "--AC-report",
        choices=["full", "compact", "none"],
        default="full",
        help="Verbosity of per-molecule report. 'none' silences everything, "
            "'compact' shows only molecule name and cluster count, "
            "'full' shows the full diagnostic trace."
    )

    parser.add_argument(
        "--warnings",
        choices=["show", "hide", "file"],
        default="show",
        help="How to handle warnings. 'show' prints to stderr (default), "
            "'hide' suppresses entirely, 'file' writes to warnings.log."
    )

    args = parser.parse_args()

    ###      USAGE OF POROSITY DATA
    if args.porosity is not None and args.eps is not None:        
        warnings.warn(
            "Both --porosity and --eps were provided. --porosity takes precedence; "
            "--eps will be ignored. Using LCD/2 from porosity data."
        )
        resolved_default_eps = None
    else:
        resolved_default_eps = args.eps    # may be None → auto from molecular radius

    ###      PERSISTENCE OPTIONS
    if args.no_persistence:
        use_persistence = False
    elif args.use_persistence:
        use_persistence = True
    else:
        use_persistence = True

    persistence_params = {
        "alpha_values": args.alpha_values,
        "only_current_outside": args.only_current_outside,
        "mode": args.persistence_mode,
    }

    ###     ADJUSTING WARNING MODE



    if args.warnings == "hide":
        warnings.filterwarnings("ignore")
        RDLogger.DisableLog("rdApp.*")   # was "rdApp.warning" -- also silences rdApp.error
    elif args.warnings == "file":
        RDLogger.DisableLog("rdApp.*")  # same fix here
        logging.captureWarnings(True)
        warn_logger  = logging.getLogger("py.warnings")
        warn_handler = logging.FileHandler("warnings.log", mode="w", encoding="utf-8")
        warn_handler.setFormatter(logging.Formatter(
            "%(asctime)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        ))
        warn_logger.addHandler(warn_handler)
        warn_logger.propagate = False

    ###     LOAD AND PROCESS THE MOLECULAR LIBRARY

    lib = MolecularLibrary(
        folder_path=args.folder,
        use_persistence=use_persistence,
        persistence_params=persistence_params,
        path_df_porosity=args.porosity,
        clustering_strategy=args.clustering_strategy,
        default_eps=resolved_default_eps,
        default_min_samples=args.min_samples,
        apply_advanced_clustering=not args.no_advanced_clustering,
        report_mode=args.AC_report,
    )

    df = lib.process_library()

    print(
        "Processed library and saved descriptors to:",
        os.path.join(args.folder, "molecular_descriptors.csv")
    )