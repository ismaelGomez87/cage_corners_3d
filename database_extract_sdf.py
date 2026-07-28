import re
import shutil
import unicodedata
from pathlib import Path

import pandas as pd


# --- Configuración ---
sdf_dir = Path("../cod/cod_sdf")
output_dir = Path("../cod/porosity_cod1_sdf")
output_dir.mkdir(exist_ok=True)

porosity_df = pd.read_csv("results/COD_Profiling_35k.csv")

# Cambia "name" por la columna real que contiene el identificador/nombre
name_col = "name"


def normalize_text(s: str) -> str:
    s = str(s).strip().lower()
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^\w]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def extract_numeric_code(s: str):
    m = re.match(r"^(\d+)(?:_\d+)?$", str(s).strip())
    return m.group(1) if m else None


# Índices de archivos
all_sdf_files = list(sdf_dir.glob("*.sdf"))

files_by_stem = {f.stem: f for f in all_sdf_files}
files_by_norm_stem = {normalize_text(f.stem): f for f in all_sdf_files}

files_by_code = {}
for f in all_sdf_files:
    m = re.match(r"^(\d+)(?:_\d+)?$", f.stem)
    if m:
        files_by_code[m.group(1)] = f

matched = []
unmatched = []

for _, row in porosity_df.iterrows():
    mol_id = str(row[name_col]).strip()

    if mol_id == "?":
        unmatched.append({"query": mol_id, "reason": "unknown_name"})
        continue

    found = None

    # 1) Coincidencia por código numérico
    numeric_code = extract_numeric_code(mol_id)
    if numeric_code and numeric_code in files_by_code:
        found = files_by_code[numeric_code]

    # 2) Coincidencia exacta por stem
    if found is None and mol_id in files_by_stem:
        found = files_by_stem[mol_id]

    # 3) Coincidencia por nombre normalizado
    if found is None:
        norm_id = normalize_text(mol_id)
        found = files_by_norm_stem.get(norm_id)

    if found is not None:
        dest = output_dir / found.name
        shutil.copy2(found, dest)
        matched.append({
            "query": mol_id,
            "sdf_file": found.name,
            "output_path": str(dest)
        })
    else:
        unmatched.append({"query": mol_id, "reason": "not_found"})

matched_df = pd.DataFrame(matched)
unmatched_df = pd.DataFrame(unmatched)

matched_df.to_csv("matched_sdf.csv", index=False)
unmatched_df.to_csv("unmatched_sdf.csv", index=False)

print(f"Copiados: {len(matched_df)}")
print(f"No encontrados: {len(unmatched_df)}")