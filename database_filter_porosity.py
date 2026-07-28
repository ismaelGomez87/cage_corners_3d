#!/usr/bin/env python3
"""
process_porosity.py

Parse raw porosity descriptor output (pore-detection tool output) into a
cleaned, filtered CSV (and optional plain-text molecule-name list).

Usage examples
--------------
    python process_porosity.py -i data/Cage_molecules_shape_50/porosity_descriptors_raw \
        -o data/Cage_molecules_shape_50/Cages_porosity_50.csv

    python process_porosity.py -i raw.txt -o out.csv --lcd-min 1.5 --top-n 25 \
        --names-out filtered_names.txt

Run `python process_porosity.py -h` for the full list of options.
"""

import argparse
import logging
import re
import sys
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #

# Column name used for the molecule identifier throughout the pipeline.
MOL_NAME = "molecule"

# Matches lines like:
# & Triangle100983420 LCD 1.90234 PER 0.426487 ISA 10.9858 NW 2 NEP 6 ...
LINE_PATTERN = re.compile(r"^\s*&\s*(?P<name>\S+)\s+(?P<rest>.+)$")
KEY_VALUE_SPLIT = re.compile(r"\s+(?=[A-Za-z]+\s+[-+]?\d*\.?\d+)")


def parse_line(line: str) -> dict:
    """
    Parse a single raw descriptor line into a dict of {molecule, KEY1: val1, ...}.

    Raises ValueError if the line doesn't match the expected format, so callers
    can decide how to handle/log the failure (rather than silently swallowing it).
    """
    line = line.strip().lstrip("&").strip()
    if not line:
        raise ValueError("empty line")

    # Split on whitespace, keeping KEY/VALUE pairs together.
    tokens = re.split(r"\s+", line)
    if len(tokens) < 3:
        raise ValueError(f"not enough tokens to parse: {line!r}")

    name = tokens[0]
    values = tokens[1:]

    if len(values) % 2 != 0:
        raise ValueError(f"unpaired key/value tokens in line: {line!r}")

    row = {MOL_NAME: name}
    for i in range(0, len(values), 2):
        key = values[i]
        raw_val = values[i + 1]
        try:
            row[key] = float(raw_val)
        except ValueError as exc:
            raise ValueError(
                f"could not convert value {raw_val!r} for key {key!r} in line: {line!r}"
            ) from exc

    return row


def load_raw_data(filepath: Path, logger: logging.Logger) -> list:
    """
    Read a raw descriptor file and parse every non-empty line.

    Malformed lines are logged (with line number + content) and skipped, rather
    than being silently dropped as in the original `except: pass`.
    """
    data = []
    n_ok, n_failed = 0, 0

    with filepath.open("r", encoding="utf-8", newline=None) as f:
        # newline=None enables Python's universal-newline handling, so files
        # with Windows (\r\n), Unix (\n), or old-Mac (\r) line endings all
        # parse correctly regardless of which OS produced or reads them.
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                data.append(parse_line(line))
                n_ok += 1
            except ValueError as exc:
                n_failed += 1
                logger.warning("Skipping line %d: %s", lineno, exc)

    logger.info("Parsed %d lines successfully, %d skipped.", n_ok, n_failed)
    return data


# --------------------------------------------------------------------------- #
# Processing
# --------------------------------------------------------------------------- #

def build_dataframe(data: list) -> pd.DataFrame:
    if not data:
        raise ValueError("No valid rows parsed from input file.")
    return pd.DataFrame(data)


def filter_and_sort(
    df: pd.DataFrame,
    lcd_min: float = 1.0,
    per_exclude: float = 1.0,
    sort_by: str = "LCD",
    ascending: bool = False,
) -> pd.DataFrame:
    """
    Apply the same cleaning/filtering steps as the original script, but with
    thresholds exposed as parameters instead of hardcoded.
    """
    required_cols = {"LCD", "PER"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Input data is missing expected column(s): {missing}")

    df = (
        df.replace(-1, pd.NA)
        .dropna(subset=["LCD", "PER"])
        .query("PER != @per_exclude and LCD >= @lcd_min")
        .sort_values(by=sort_by, ascending=ascending)
        .reset_index(drop=True)
    )
    return df


def clean_molecule_names(df: pd.DataFrame, strip_path: bool = True) -> pd.DataFrame:
    """Strip any path components from molecule names (e.g. 'dir/name' -> 'name')."""
    if strip_path:
        # Handle both '/' and '\' separators so it behaves the same on
        # Windows and Linux regardless of how the raw file was generated.
        df[MOL_NAME] = df[MOL_NAME].str.replace("\\", "/", regex=False).str.split("/").str[-1]
    return df


def strip_trailing_index(names: pd.Series) -> pd.Series:
    """Remove a trailing '_<digits>' suffix, e.g. 'Triangle_3' -> 'Triangle'."""
    return names.str.replace(r"_\d+$", "", regex=True)


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #

def save_csv(df: pd.DataFrame, output_path: Path, top_n: int = None) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, sep=",", index=False)
    if top_n:
        top_path = output_path.with_name(f"{output_path.stem}_top{top_n}{output_path.suffix}")
        df.head(top_n).to_csv(top_path, sep=",", index=False)


def save_name_list(df: pd.DataFrame, output_path: Path, top_n: int = None) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    names = strip_trailing_index(df[MOL_NAME]).drop_duplicates()
    if top_n:
        names = names.head(top_n)
    names.to_csv(output_path, index=False, header=False)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parse and filter raw porosity descriptor output into a CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-i", "--input", required=True, type=Path,
        help="Path to the raw descriptor file (e.g. porosity_descriptors_raw)",
    )
    parser.add_argument(
        "-o", "--output", required=True, type=Path,
        help="Path to write the filtered CSV (e.g. Cages_porosity_50.csv)",
    )
    parser.add_argument(
        "--lcd-min", type=float, default=1.0,
        help="Minimum LCD value to keep (rows with LCD below this are dropped)",
    )
    parser.add_argument(
        "--per-exclude", type=float, default=1.0,
        help="PER value to exclude (rows with PER equal to this are dropped)",
    )
    parser.add_argument(
        "--sort-by", type=str, default="LCD",
        help="Column to sort the resulting DataFrame by",
    )
    parser.add_argument(
        "--ascending", action="store_true",
        help="Sort ascending instead of the default descending",
    )
    parser.add_argument(
        "--top-n", type=int, default=None,
        help="If set, also write a second CSV containing only the top N rows",
    )
    parser.add_argument(
        "--names-out", type=Path, default=None,
        help="If set, write a deduplicated plain-text list of molecule names "
             "(trailing '_<digits>' suffixes stripped) to this path",
    )
    parser.add_argument(
        "--keep-path", action="store_true",
        help="Keep full path in molecule names instead of stripping to basename",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Enable debug-level logging",
    )
    return parser.parse_args(argv)


def setup_logger(verbose: bool) -> logging.Logger:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    return logging.getLogger("process_porosity")


def main(argv=None) -> int:
    args = parse_args(argv)
    logger = setup_logger(args.verbose)

    if not args.input.exists():
        logger.error("Input file not found: %s", args.input)
        return 1

    try:
        data = load_raw_data(args.input, logger)
        df = build_dataframe(data)
        df = filter_and_sort(
            df,
            lcd_min=args.lcd_min,
            per_exclude=args.per_exclude,
            sort_by=args.sort_by,
            ascending=args.ascending,
        )
        df = clean_molecule_names(df, strip_path=not args.keep_path)
    except ValueError as exc:
        logger.error("Processing failed: %s", exc)
        return 1

    logger.info("Final dataset shape: %s", df.shape)
    logger.debug("Preview:\n%s", df.head(25))

    save_csv(df, args.output, top_n=args.top_n)
    logger.info("Wrote CSV to %s", args.output)

    if args.names_out:
        save_name_list(df, args.names_out, top_n=args.top_n)
        logger.info("Wrote molecule name list to %s", args.names_out)

    return 0


if __name__ == "__main__":
    sys.exit(main())