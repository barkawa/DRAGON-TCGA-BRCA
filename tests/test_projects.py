"""Project selection and cache isolation for the two TCGA assays."""

import pytest

from dragon_brca.resources import set_thread_limits

set_thread_limits()

from dragon_brca import gdc, paths
from dragon_brca.download import expression, methylation


@pytest.mark.parametrize("assay", [methylation, expression])
def test_project_selects_query_and_cache(monkeypatch, tmp_path, assay):
    monkeypatch.setattr(paths, "PYTHON_DATA_DIR", tmp_path)
    projects = []

    def query_files(filters, fields):
        assert filters["op"] == "and"
        conditions = {
            item["content"]["field"]: item["content"]["value"] for item in filters["content"]
        }
        projects.append(conditions["cases.project.project_id"])
        assert conditions["access"] == ["open"]
        assert "analysis.workflow_type" in conditions
        return [{"file_id": "example"}]

    monkeypatch.setattr(gdc, "query_files", query_files)

    # A cached table lets us exercise the real path lookup without downloading.
    original = paths.parquet_dir() / f"{assay.DATASET}.parquet"
    other = paths.parquet_dir() / f"TCGA-UVM_{assay.DATASET}.parquet"
    original.touch()
    other.touch()

    assert assay.download() == original
    assert assay.download(project="TCGA-UVM") == other
    assert projects == [["TCGA-BRCA"], ["TCGA-UVM"]]


def test_empty_project_cannot_create_a_cached_assay(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "PYTHON_DATA_DIR", tmp_path)
    monkeypatch.setattr(gdc, "query_files", lambda filters, fields: [])

    with pytest.raises(ValueError, match="TCGA-UNKNOWN"):
        expression.download(project="TCGA-UNKNOWN")

    assert not list(tmp_path.iterdir())
