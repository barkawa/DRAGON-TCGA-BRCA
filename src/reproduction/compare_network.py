"""Compare saved DRAGON matrices with the paper, reading one row at a time."""
import csv
import json
import math
from pathlib import Path
import sys

PAPER = {
    "samples": 765,
    "methylation_variables": 1557,
    "expression_variables": 1311,
    "genes_in_both_layers": 1280,
    "edges_fdr_0.005": 3631,
    "connected_nodes": 2106,
    "connected_methylation_nodes": 1168,
    "connected_expression_nodes": 938,
    "cross_layer_edges_fdr_0.05": 769,
    "same_gene_edges_fdr_0.05": 333,
    "same_gene_positive_fdr_0.05": 26,
    "same_gene_negative_fdr_0.05": 307,
}

# Signed methylation neighbors of the four expression genes in Table 3.
TABLE_3 = {
    "ZFP57": "-ZFP57 -SKOR2 +ZNF121 +IRF6 +RHOXF1 -MNX1 -VAX2 +ZNF821 +ZNF181 -ZNF559 +ZNF521 +ZNF853",
    "ZNF334": "-ZNF334 -ZNF266 -KLF2 -ZKSCAN4 +HOXC8 -ZNF746 -HOXC9 +ZFP1 +ZNF728 -ZSCAN25 +NPAS1",
    "NR6A1": "+FOXO6 +IKZF3 -JRK +NR5A1 +NFIC -ZNF654 -FOXR1 +ETV2 +ELK3 -FOXP1",
    "MYRFL": "-MYRFL -ZFP69B -AHR +HOXB7 -ZNF467 +THAP12 -ZNF251 +MTF1 +ARID5A +RORB",
}


def compare(folder):
    folder = Path(folder)
    observed = dict.fromkeys(PAPER, 0)
    with (folder / "dragon_input_mat.tsv").open() as stream:
        reader = csv.reader(stream, delimiter="\t")
        columns = next(reader)[1:]
        observed["samples"] = sum(1 for row in reader if row)
    meth = {x.removesuffix("_methylation") for x in columns if x.endswith("_methylation")}
    expr = {x.removesuffix("_expr") for x in columns if x.endswith("_expr")}
    observed.update(methylation_variables=len(meth), expression_variables=len(expr),
                    genes_in_both_layers=len(meth & expr))
    connected = set()
    table_3_edges = {gene: [] for gene in TABLE_3}
    strongest_cross = None
    with (folder / "dragon_mat.tsv").open() as weights, (folder / "dragon_adj_p.tsv").open() as qvalues:
        wr = csv.reader(weights, delimiter="\t")
        qr = csv.reader(qvalues, delimiter="\t")
        header = next(wr)
        if header != next(qr):
            raise ValueError("Matrix headers differ")
        names = header[1:]
        if len(set(names)) != len(names) or set(names) != set(columns):
            raise ValueError("Matrix variables differ from input variables")
        for i, name in enumerate(names):
            wrow, qrow = next(wr), next(qr)
            if wrow[0] != name or qrow[0] != name or len(wrow) != len(header) or len(qrow) != len(header):
                raise ValueError("Matrix row labels or dimensions differ")
            for j in range(i + 1, len(names)):
                weight, q = float(wrow[j + 1]), float(qrow[j + 1])
                if not math.isfinite(weight) or not math.isfinite(q) or not 0 <= q <= 1:
                    raise ValueError("Invalid partial correlation or adjusted p-value")
                other = names[j]
                if q < 0.005 and weight != 0:
                    observed["edges_fdr_0.005"] += 1
                    connected.update((name, other))
                cross = name.endswith("_methylation") != other.endswith("_methylation")
                if cross and q < 0.05 and weight != 0:
                    observed["cross_layer_edges_fdr_0.05"] += 1
                    methylation, expression = (name, other) if name.endswith("_methylation") else (other, name)
                    methylation_gene = methylation.removesuffix("_methylation")
                    expression_gene = expression.removesuffix("_expr")
                    if expression_gene in table_3_edges:
                        table_3_edges[expression_gene].append((methylation_gene, weight))
                    if strongest_cross is None or abs(weight) > abs(strongest_cross["partial_correlation"]):
                        strongest_cross = {"expression": expression_gene, "methylation": methylation_gene,
                                           "partial_correlation": weight, "fdr": q}
                    if name.rsplit("_", 1)[0] == other.rsplit("_", 1)[0]:
                        observed["same_gene_edges_fdr_0.05"] += 1
                        observed["same_gene_positive_fdr_0.05" if weight > 0 else "same_gene_negative_fdr_0.05"] += 1
        if next(wr, None) is not None or next(qr, None) is not None:
            raise ValueError("Unexpected extra matrix rows")
    observed["connected_nodes"] = len(connected)
    observed["connected_methylation_nodes"] = sum(x.endswith("_methylation") for x in connected)
    observed["connected_expression_nodes"] = sum(x.endswith("_expr") for x in connected)
    result = {key: {"paper": value, "observed": observed[key], "difference": observed[key] - value}
              for key, value in PAPER.items()}
    table_3 = {}
    for gene, expected in TABLE_3.items():
        published = expected.split()
        edges = sorted(table_3_edges[gene], key=lambda edge: -abs(edge[1]))
        signed = [("+" if weight > 0 else "-") + neighbor for neighbor, weight in edges]
        table_3[gene] = {"paper": published, "observed": signed,
                         "signed_neighbors_in_common": len(set(published) & set(signed))}
    report = {"source": "dragon.pdf, pages 7–9 (Figure 5, accompanying text, and Table 3)",
              "scope": "Aggregate agreement does not establish identical edges; a reference edge list is required.",
              "comparison": result, "table_3": table_3, "strongest_cross_layer_edge": strongest_cross}
    metadata = folder / "run_metadata.json"
    if metadata.exists():
        report["run_metadata"] = json.loads(metadata.read_text())
    output = folder / "paper_comparison.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    compare(sys.argv[1])
