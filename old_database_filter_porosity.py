import re
import pandas as pd

MOL_NAME = "molecule"

pattern = re.compile(
    r"&\s*(?P<name>.*?)\s+LCD\s+(?P<LCD>[-+]?\d*\.?\d+)\s+PER\s+(?P<PER>[-+]?\d*\.?\d+)\s+ISA\s+(?P<ISA>[-+]?\d*\.?\d+)"
)


def parse_line(line):
    line = line.strip().lstrip("&").strip()
    
    # Split using keywords (keep them)
    tokens = re.split(r'\s+(LCD|PER|ISA)\s+', line)
    
    name = tokens[0]
    values = tokens[1:]
    
    row = {MOL_NAME: name}
    
    for i in range(0, len(values), 2):
        key = values[i]
        value = float(values[i+1])
        row[key] = value
    
    return row


data = []
# with open("results\\COD_PROFILING_280k", "r") as f:
with open("data/Cage_molecules_shape_50/porosity_descriptors_raw", "r") as f:
    for line in f:
        if line.strip():
            try:
                data.append(parse_line(line))
            except:
                pass  # or log errors

print(data)

porosity_df = pd.DataFrame(data)


print(porosity_df)

porosity_df = (
    porosity_df
    .replace(-1, pd.NA)                     # tratar -1 como missing
    .dropna(subset=["LCD", "PER"])          # quitar filas inválidas
    .query("PER != 1 and LCD >= 1")         # filtros clave
    .sort_values(by="LCD", ascending=False) # ordenar
    .reset_index(drop=True)
)


porosity_df[MOL_NAME] = porosity_df[MOL_NAME].str.split("/").str[-1]

porosity_df.to_csv("data/Cage_molecules_shape_50/Cages_porosity_50.csv", sep = ",", index = False)

# porosity_df.to_csv("results/COD_Porosity_10k.csv", sep = ",", index = False)
# porosity_df.head(25).to_csv("results/COD_Porosity_25best.csv", sep = ",", index = False)

print(porosity_df.head(25))
print(porosity_df.shape)


###     Plain txt file
porosity_df[MOL_NAME] = porosity_df[MOL_NAME].str.replace(r"_\d+$", "", regex=True)
porosity_df[MOL_NAME].drop_duplicates()
# porosity_df[MOL_NAME].head(25).to_csv("results/COD_filtered_25.txt", index=False, header=False)
# porosity_df[MOL_NAME].to_csv("results/COD_filtered_10k_from_280k.txt", index=False, header=False)