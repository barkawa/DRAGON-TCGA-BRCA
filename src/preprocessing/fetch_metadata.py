"""Fetch only GDC metadata for the locally cached reference cohort."""
import argparse
import csv
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


BASE = "https://api.gdc.cancer.gov"
EXTERNAL = Path("data/external")


def records(endpoint, filters, fields):
    query = {"op": "and", "content": [
        {"op": "in", "content": {"field": key, "value": [value]}}
        for key, value in filters.items()
    ]}
    params = urlencode({"filters": json.dumps(query), "size": 3000, "fields": fields})
    with urlopen(f"{BASE}/{endpoint}?{params}", timeout=60) as response:
        data = json.load(response)["data"]
    if not data["hits"] or len(data["hits"]) != data["pagination"]["total"]:
        raise ValueError(f"Missing or incomplete GDC {endpoint} metadata")
    return data["hits"]


def write_table(path, fields, rows):
    if not rows:
        raise ValueError(f"No metadata rows for {path}")
    temporary = path.with_suffix(".part")
    with temporary.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(fields)
        writer.writerows(rows)
    temporary.replace(path)


def main(metadata_dir):
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    assay_filters = {"methylation": {"type": "methylation_beta_value",
        "platform": "Illumina Human Methylation 450",
        "analysis.workflow_type": "SeSAMe Methylation Beta Estimation"},
        "gene_expression": {"type": "gene_expression",
        "data_type": "Gene Expression Quantification", "analysis.workflow_type": "STAR - Counts"}}
    for assay, selection in assay_filters.items():
        path = EXTERNAL / f"TCGA_BRCA_{assay}_manifest.txt"
        if path.is_file():
            continue
        key = "expression" if assay == "gene_expression" else assay
        hits = (json.loads((metadata_dir / f"dragon-gdc-{key}.json").read_text())
                if metadata_dir else records("files", {
                    "cases.project.project_id": "TCGA-BRCA", "cases.demographic.sex_at_birth": "female",
                    "access": "open", "state": "released", **selection,
                }, "file_id,file_name,file_size,md5sum,cases.samples.submitter_id,"
                   "cases.samples.sample_type,associated_entities.entity_submitter_id"))
        rows = []
        for hit in hits:
            sample, = [sample for case in hit["cases"] for sample in case["samples"]]
            entity, = hit["associated_entities"]
            barcode = entity["entity_submitter_id"]
            if not barcode.startswith(sample["submitter_id"] + "-"):
                raise ValueError(f"Conflicting sample and aliquot barcodes for {hit['file_id']}")
            rows.append((hit["file_id"], hit["file_name"], hit["file_size"], hit["md5sum"],
                         sample["submitter_id"], sample["sample_type"], barcode))
        write_table(path, ("id", "file_name", "size", "md5", "sample_id", "sample_type", "aliquot"), rows)
        print(f"{assay}: {len(rows)} GDC metadata records")

    path = EXTERNAL / "TCGA_BRCA_clinical.tsv"
    if not path.is_file():
        cases = (json.loads((metadata_dir / "dragon-gdc-clinical.json").read_text())
                 if metadata_dir else records("cases", {"project.project_id": "TCGA-BRCA",
                     "demographic.sex_at_birth": "female"},
                     "case_id,submitter_id,demographic.sex_at_birth,demographic.race,demographic.ethnicity"))
        rows = [(case["submitter_id"], case["demographic"]["sex_at_birth"],
                 case["demographic"].get("race"), case["demographic"].get("ethnicity")) for case in cases]
        write_table(path, ("submitter_id", "gender", "race", "ethnicity"), rows)
        print(f"clinical: {len(rows)} GDC metadata records")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-dir", type=Path, help="Directory with previously fetched GDC JSON responses")
    main(parser.parse_args().metadata_dir)
