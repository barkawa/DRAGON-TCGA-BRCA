"""Tests of the GDC batching and archive handling, on synthetic data (no network).

The archives built here look like the ones ``POST /data`` returns: a tar.gz
with ``<file_id>/<file_name>`` per file plus a ``MANIFEST.txt``.
"""

import hashlib
import io
import tarfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from dragon_brca import gdc


def make_file(file_id: str, content: bytes) -> dict:
    """File metadata as ``query_files`` returns it, for the given content."""
    return {
        "file_id": file_id,
        "file_name": f"{file_id}.txt",
        "file_size": len(content),
        "md5sum": hashlib.md5(content).hexdigest(),
    }


def write_archive(path: Path, members: dict[str, bytes]) -> Path:
    """Write a tar.gz with the given ``{name: content}`` members and a MANIFEST.txt."""
    members = {"MANIFEST.txt": b"id\tfilename\n", **members}
    with tarfile.open(path, mode="w:gz") as tar:
        for name, content in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    return path


def member_name(file: dict) -> str:
    return f"{file['file_id']}/{file['file_name']}"


CONTENTS = {"aaa": b"probe\tbeta\ncg1\t0.1\n", "bbb": b"probe\tbeta\ncg2\t0.2\ncg3\t0.3\n"}


@pytest.fixture
def batch() -> list[dict]:
    return [make_file(file_id, content) for file_id, content in CONTENTS.items()]


# ---------------------------------------------------------------------------
# read_archive: acceptance and rejection
# ---------------------------------------------------------------------------


def test_read_archive_accepts_valid_archive(tmp_path, batch):
    archive = write_archive(tmp_path / "batch-0.tar.gz", {member_name(f): CONTENTS[f["file_id"]] for f in batch})
    result = dict(gdc.read_archive(archive, batch))
    # MANIFEST.txt is skipped; every file comes back with its content.
    assert result == CONTENTS


def test_read_archive_rejects_bad_md5(tmp_path, batch):
    batch[0]["md5sum"] = "0" * 32
    archive = write_archive(tmp_path / "batch-0.tar.gz", {member_name(f): CONTENTS[f["file_id"]] for f in batch})
    with pytest.raises(gdc.ArchiveError, match="MD5"):
        list(gdc.read_archive(archive, batch))


def test_read_archive_rejects_wrong_size(tmp_path, batch):
    members = {member_name(f): CONTENTS[f["file_id"]] for f in batch}
    members[member_name(batch[0])] += b"extra"
    archive = write_archive(tmp_path / "batch-0.tar.gz", members)
    with pytest.raises(gdc.ArchiveError, match="bytes"):
        list(gdc.read_archive(archive, batch))


def test_read_archive_rejects_missing_member(tmp_path, batch):
    archive = write_archive(tmp_path / "batch-0.tar.gz", {member_name(batch[0]): CONTENTS["aaa"]})
    with pytest.raises(gdc.ArchiveError, match="missing"):
        list(gdc.read_archive(archive, batch))


def test_read_archive_rejects_unexpected_member(tmp_path, batch):
    members = {member_name(f): CONTENTS[f["file_id"]] for f in batch}
    members["zzz/zzz.txt"] = b"not requested"
    archive = write_archive(tmp_path / "batch-0.tar.gz", members)
    with pytest.raises(gdc.ArchiveError, match="unexpected"):
        list(gdc.read_archive(archive, batch))


def test_read_archive_rejects_truncated_gzip(tmp_path, batch):
    archive = write_archive(tmp_path / "batch-0.tar.gz", {member_name(f): CONTENTS[f["file_id"]] for f in batch})
    data = archive.read_bytes()
    archive.write_bytes(data[: len(data) // 2])
    with pytest.raises(gdc.ArchiveError, match="cannot read"):
        list(gdc.read_archive(archive, batch))


def test_read_archive_rejects_non_gzip(tmp_path, batch):
    # What the GDC sends for a single-file request without "compress": the bare file.
    archive = tmp_path / "batch-0.tar.gz"
    archive.write_bytes(CONTENTS["aaa"])
    with pytest.raises(gdc.ArchiveError, match="cannot read"):
        list(gdc.read_archive(archive, batch))


# ---------------------------------------------------------------------------
# make_batches
# ---------------------------------------------------------------------------


def sized_file(file_id: str, size: int) -> dict:
    return {"file_id": file_id, "file_name": f"{file_id}.txt", "file_size": size, "md5sum": ""}


def ids(batches: list[list[dict]]) -> list[list[str]]:
    return [[file["file_id"] for file in batch] for batch in batches]


def test_make_batches_sorts_and_respects_target():
    files = [sized_file("d", 40), sized_file("b", 40), sized_file("a", 40), sized_file("c", 40)]
    # Two 40-byte files fit into 100 bytes, a third would not.
    assert ids(gdc.make_batches(files, target_bytes=100)) == [["a", "b"], ["c", "d"]]


def test_make_batches_large_file_gets_own_batch():
    files = [sized_file("a", 10), sized_file("b", 500), sized_file("c", 10)]
    assert ids(gdc.make_batches(files, target_bytes=100)) == [["a"], ["b"], ["c"]]


def test_make_batches_exact_fit_and_empty():
    files = [sized_file("a", 50), sized_file("b", 50), sized_file("c", 1)]
    assert ids(gdc.make_batches(files, target_bytes=100)) == [["a", "b"], ["c"]]
    assert gdc.make_batches([], target_bytes=100) == []


def test_make_batches_is_independent_of_input_order():
    files = [sized_file(name, 30) for name in "edcba"]
    assert gdc.make_batches(files, 100) == gdc.make_batches(list(reversed(files)), 100)


# ---------------------------------------------------------------------------
# write_parquet (phase 2) on archives that are already "downloaded"
# ---------------------------------------------------------------------------

SCHEMA = pa.schema([("file_id", pa.string()), ("n_lines", pa.int32())])


def count_lines(file: dict, content: bytes) -> pa.Table:
    """A minimal parse callback: one row per file with its line count."""
    return pa.table({"file_id": [file["file_id"]], "n_lines": [content.count(b"\n")]})


def write_batches(download_dir: Path, batches: list[list[dict]], contents: dict[str, bytes]) -> None:
    for k, batch in enumerate(batches):
        write_archive(gdc.batch_path(download_dir, k), {member_name(f): contents[f["file_id"]] for f in batch})


def test_write_parquet_writes_all_files_and_deletes_archives(tmp_path):
    contents = {"a": b"1\n", "b": b"1\n2\n", "c": b"1\n2\n3\n"}
    batches = [[make_file("a", contents["a"]), make_file("b", contents["b"])], [make_file("c", contents["c"])]]
    write_batches(tmp_path, batches, contents)

    parquet_file = tmp_path / "test.parquet"
    gdc.write_parquet(batches, tmp_path, parquet_file, count_lines, SCHEMA, {"gdc_data_release": "test"})

    table = pq.read_table(parquet_file)
    assert table.schema.field("n_lines").type == pa.int32()  # int64 from the callback was cast
    assert dict(zip(table["file_id"].to_pylist(), table["n_lines"].to_pylist())) == {"a": 1, "b": 2, "c": 3}
    assert pq.read_schema(parquet_file).metadata[b"gdc_data_release"] == b"test"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["test.parquet"]


def test_write_parquet_deletes_bad_archive_and_stops(tmp_path):
    contents = {"a": b"1\n", "b": b"1\n2\n"}
    batches = [[make_file("a", contents["a"])], [make_file("b", contents["b"])]]
    write_batches(tmp_path, batches, contents)
    batches[1][0]["md5sum"] = "0" * 32  # the second archive no longer matches

    parquet_file = tmp_path / "test.parquet"
    with pytest.raises(gdc.ArchiveError):
        gdc.write_parquet(batches, tmp_path, parquet_file, count_lines, SCHEMA)

    # The bad archive is gone (to be downloaded again), the good one is kept,
    # and neither the parquet file nor its .part file exists.
    assert sorted(path.name for path in tmp_path.iterdir()) == ["batch-0.tar.gz"]
