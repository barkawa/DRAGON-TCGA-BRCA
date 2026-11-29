from netZooPy.dragon import *
import pandas
import os
import sys
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter


def read_model_input(path):
    if Path(path).suffix.lower() != ".parquet":
        return pandas.read_table(path, header=0, index_col=0)

    try:
        matrix = pandas.read_parquet(path, engine="pyarrow")
    except ImportError as error:
        raise SystemExit(
            "Reading Parquet requires PyArrow. In the reference environment, "
            "run: python -m pip install --no-deps pyarrow==21.0.0"
        ) from error
    if "TCGA_barcode" not in matrix.columns:
        raise ValueError(f"Missing TCGA_barcode column in {path}")
    return matrix.set_index("TCGA_barcode", verify_integrity=True)


expr_file = sys.argv[1]
meth_file = sys.argv[2]
out_dir = sys.argv[3]

input_started = perf_counter()
expr = read_model_input(expr_file)
meth = read_model_input(meth_file)
print(f"Model input loading: {perf_counter() - input_started:.3f} s", flush=True)

# which ids are in both?
all_data = pandas.merge(expr,meth,on="TCGA_barcode",how="inner",validate="one_to_one")

# subset only the ones we want for dragon

meth_data = all_data.filter(regex='methylation')
exp_data = all_data.filter(regex='expr')

# run dragon

lambdas, lambdas_landscape = estimate_penalty_parameters_dragon(meth_data,exp_data)
print("DRAGON lambdas:", lambdas, flush=True)

r = get_partial_correlation_dragon(meth_data,exp_data,lambdas)
newnames = sum([meth_data.columns.tolist(),exp_data.columns.tolist()],[])

out_dir_long = "data/processed/" + out_dir
if not os.path.exists(out_dir_long):
    os.makedirs(out_dir_long)

df = pandas.DataFrame(r,columns=newnames,index=newnames)
df.to_csv(out_dir_long + "/dragon_mat.tsv",sep="\t")

all_data.to_csv(out_dir_long + "/dragon_input_mat.tsv",sep="\t")

n = exp_data.shape[0]
# The matrix and lambdas use methylation first, expression second.
# Set the environment flag only for a comparison with the original script bug.
p1 = meth_data.shape[1]
p2 = exp_data.shape[1]
legacy_order = os.environ.get("DRAGON_LEGACY_PVALUE_ORDER") == "1"
if legacy_order:
    p1, p2 = p2, p1
with open(out_dir_long + "/run_metadata.json", "w") as metadata:
    json.dump({"samples": n, "methylation_variables": meth_data.shape[1],
               "expression_variables": exp_data.shape[1],
               "netzoopy_version": version("netzoopy"),
               "lambdas": [float(value) for value in lambdas],
               "legacy_pvalue_layer_order": legacy_order}, metadata, indent=2)

print(f"Estimating edge significance for {n} samples and blocks of {p1}, {p2} variables", flush=True)

adj_p_vals, p_vals = estimate_p_values_dragon(r, n, p1, p2, lambdas)

df_adj = pandas.DataFrame(adj_p_vals,columns=newnames,index=newnames)
df_adj.to_csv(out_dir_long + "/dragon_adj_p.tsv",sep="\t")

df_raw = pandas.DataFrame(p_vals,columns=newnames,index=newnames)
df_raw.to_csv(out_dir_long + "/dragon_raw_p.tsv",sep="\t")

