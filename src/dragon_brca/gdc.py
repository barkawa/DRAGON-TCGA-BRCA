"""Query GDC files and convert their batch archives to Parquet.

``build_parquet()`` sorts the files by ID and groups them into batches by
uncompressed size. It downloads one gzipped tar archive per batch with
``POST /data``. Parallel requests make use of multiple connections, and
completed archives are reused when a run resumes.

The writer streams archives in batch order. It checks each member's size
and MD5 before passing it to the parser, and checks for missing members at
the end of each archive. Once all batches pass and the Parquet file is
closed and renamed, the writer deletes the archives.

Each dataset provides its query filters, fields, parser, and output schema::

    files = gdc.query_files(FILTERS, FIELDS)
    gdc.build_parquet(files, "methylation", parse_file, SCHEMA)

The parser receives one file's metadata from ``query_files()`` and its raw
bytes. It returns a PyArrow table with the columns of ``SCHEMA``.
"""

import datetime
import hashlib
import os
import tarfile
import threading
import zlib
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from dragon_brca import paths
from dragon_brca.http import DEFAULT_TIMEOUT, part_path, save_response

GDC_API = "https://api.gdc.cancer.gov"

# About 4 methylation or 12 expression files per batch. A larger batch
# saves requests and takes longer to download again after an interruption.
BATCH_TARGET_BYTES = 50 * 1024 * 1024

# Number of parallel connections. The GDC sends roughly 2-3 MB/s per
# connection, so the total speed grows with the number of connections
# (measured up to 32 without errors).
DEFAULT_CONNECTIONS = 16

# Attempts per batch download when the connection fails (network errors
# only). A few attempts cover the GDC's occasional dropped connections.
DOWNLOAD_ATTEMPTS = 3

# Fields every file query needs, because batching and validation use them.
REQUIRED_FILE_FIELDS = ["file_id", "file_name", "file_size", "md5sum"]

# Number of hits per page of a query. The GDC allows large pages, so a
# dataset with a few thousand files needs only a few requests.
QUERY_PAGE_SIZE = 1000


class ArchiveError(Exception):
    """A downloaded archive is unreadable or does not match the metadata."""


def make_client(connections: int = 1) -> httpx.Client:
    """Create a GDC client with a pool of up to ``connections`` connections.

    All download threads can share this client.
    """
    limits = httpx.Limits(max_connections=connections, max_keepalive_connections=connections)
    return httpx.Client(base_url=GDC_API, timeout=DEFAULT_TIMEOUT, limits=limits)


# ---------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------


def query(
    endpoint: str,
    filters: dict,
    fields: list[str],
    sort: str,
    expand: list[str] | None = None,
) -> list[dict]:
    """Return all hits from a paginated GDC search endpoint.

    ``filters`` is a GDC filter in JSON form, for example
    ``{"op": "in", "content": {"field": "cases.project.project_id",
    "value": ["TCGA-BRCA"]}}``. Each hit is a dict with the requested fields.
    Sort by a field that identifies a hit, such as ``"file_id:asc"``, to keep
    the order stable across pages.
    """
    hits = []
    with make_client() as client:
        while True:
            body = {
                "filters": filters,
                "fields": ",".join(fields),
                "size": QUERY_PAGE_SIZE,
                "from": len(hits),  # offset of the first hit, starting at 0
                "sort": sort,
                "format": "JSON",
            }
            if expand:
                body["expand"] = ",".join(expand)

            response = client.post(f"/{endpoint}", json=body)
            response.raise_for_status()
            result = response.json()

            # Some query errors (e.g. sorting on an unknown field) come back
            # with status 200, an empty hit list and an "error" entry.
            if "error" in result:
                raise RuntimeError(f"GDC query on /{endpoint} failed: {result['error']}")

            page = result["data"]
            page_hits = page["hits"]
            hits.extend(page_hits)
            if not page_hits or len(hits) >= page["pagination"]["total"]:
                return hits


def query_files(filters: dict, fields: list[str]) -> list[dict]:
    """All files matching ``filters``, with ``fields`` plus ``REQUIRED_FILE_FIELDS``."""
    all_fields = REQUIRED_FILE_FIELDS + [
        field for field in fields if field not in REQUIRED_FILE_FIELDS
    ]
    return query("files", filters, all_fields, sort="file_id:asc")


def query_assay_files(project: str, assay_filters: list[dict]) -> list[dict]:
    """Restrict one assay to a TCGA project before downloading any files."""
    project_filter = {
        "op": "in",
        "content": {"field": "cases.project.project_id", "value": [project]},
    }
    filters = {"op": "and", "content": [project_filter, *assay_filters]}
    files = query_files(filters, FILE_METADATA_FIELDS)
    if not files:
        raise ValueError(f"No matching assay files for {project}")
    return files


def data_release() -> str:
    """The current GDC data release, for example "Data Release 46.0 - August 10, 2026"."""
    with make_client() as client:
        response = client.get("/status")
        response.raise_for_status()
        return response.json()["data_release"]


# ---------------------------------------------------------------------------
# Per-file metadata columns (shared by the methylation and expression tables)
# ---------------------------------------------------------------------------

# Fields to request in addition to REQUIRED_FILE_FIELDS. Each TCGA assay file
# belongs to one case, one sample and one aliquot (checked for both datasets
# against the live API), so the nested lists in a hit all have length 1.
FILE_METADATA_FIELDS = [
    "cases.case_id",
    "cases.submitter_id",
    "cases.demographic.sex_at_birth",
    "cases.samples.submitter_id",
    "cases.samples.sample_type",
    "associated_entities.entity_submitter_id",  # the aliquot barcode
]

# Dictionary encoding stores a file's repeated metadata as one string per
# distinct value and an integer index per row.
DICT_STRING = pa.dictionary(pa.int32(), pa.string())

# The metadata columns that come first in every assay table, one value per file.
FILE_METADATA_SCHEMA = pa.schema(
    [
        ("file_id", DICT_STRING),
        ("case_id", DICT_STRING),
        ("case_submitter_id", DICT_STRING),  # e.g. TCGA-E2-A1LG
        ("sample_submitter_id", DICT_STRING),  # e.g. TCGA-E2-A1LG-01A
        ("sample_type", DICT_STRING),  # e.g. Primary Tumor, Solid Tissue Normal
        ("aliquot_submitter_id", DICT_STRING),  # e.g. TCGA-E2-A1LG-01A-21D-A14N-05
        ("sex_at_birth", DICT_STRING),  # female, male, or null if not recorded
    ]
)


def file_metadata(file: dict) -> dict[str, str | None]:
    """Flatten the nested metadata of one file hit into the metadata columns.

    A hit looks like ``{"file_id": ..., "cases": [{"case_id": ...,
    "samples": [{...}], "demographic": {...}}], "associated_entities":
    [{...}]}``. A few cases have no demographic record, so ``sex_at_birth``
    can be missing; it becomes None (null in the table).
    """
    case = file["cases"][0]
    sample = case["samples"][0]
    aliquot = file["associated_entities"][0]
    return {
        "file_id": file["file_id"],
        "case_id": case["case_id"],
        "case_submitter_id": case["submitter_id"],
        "sample_submitter_id": sample["submitter_id"],
        "sample_type": sample["sample_type"],
        "aliquot_submitter_id": aliquot["entity_submitter_id"],
        "sex_at_birth": case.get("demographic", {}).get("sex_at_birth"),
    }


def add_file_metadata(file: dict, table: pa.Table) -> pa.Table:
    """Prepend dictionary-encoded metadata columns to the assay table.

    Each metadata column repeats one value across the file's rows.
    """
    n_rows = table.num_rows
    columns = {}
    for name, value in file_metadata(file).items():
        repeated = pa.repeat(pa.scalar(value, pa.string()), n_rows)
        columns[name] = repeated.dictionary_encode()
    for name in table.column_names:
        columns[name] = table[name]
    return pa.table(columns)


# ---------------------------------------------------------------------------
# Batching
# ---------------------------------------------------------------------------


def make_batches(files: list[dict], target_bytes: int = BATCH_TARGET_BYTES) -> list[list[dict]]:
    """Group files in file_id order into batches of about ``target_bytes``.

    Start a new batch when adding the next file would exceed
    ``target_bytes``. A larger file gets its own batch. Sorting assigns the
    same files to the same batch number on resumed runs with the same input.
    """
    batches = []
    batch = []
    batch_bytes = 0
    for file in sorted(files, key=lambda file: file["file_id"]):
        file_bytes = file["file_size"]
        if batch and batch_bytes + file_bytes > target_bytes:
            batches.append(batch)
            batch = []
            batch_bytes = 0

        batch.append(file)
        batch_bytes += file_bytes

    if batch:
        batches.append(batch)
    return batches


def batch_path(download_dir: Path, k: int) -> Path:
    """Path of the downloaded archive of batch ``k``."""
    return download_dir / f"batch-{k}.tar.gz"


# ---------------------------------------------------------------------------
# Phase 1: download
# ---------------------------------------------------------------------------


def download_batch(
    client: httpx.Client,
    batch: list[dict],
    dest: Path,
    on_chunk: Callable[[int], None] | None = None,
) -> Path:
    """Download one batch as a gzipped tar archive to ``dest``.

    The archive contains ``<file_id>/<file_name>`` for each file and a
    ``MANIFEST.txt``. Request ``"compress": true`` to get an archive even for
    a single-file batch.

    Allow up to ``DOWNLOAD_ATTEMPTS`` total attempts for transport errors.
    The GDC sometimes drops connections at the start of a parallel download.
    Each retry starts at the beginning of the archive.
    """
    ids = [file["file_id"] for file in batch]
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            with client.stream("POST", "/data", json={"ids": ids, "compress": True}) as response:
                return save_response(response, dest, on_chunk)
        except httpx.TransportError as error:
            # save_response cleans up any partial download before a retry.
            if attempt == DOWNLOAD_ATTEMPTS:
                raise
            tqdm.write(f"{dest.name}: {error!r}, attempt {attempt + 1} of {DOWNLOAD_ATTEMPTS}")


class _Cancelled(Exception):
    """Raised inside a download thread to stop it early."""


def download_batches(
    batches: list[list[dict]],
    download_dir: Path,
    connections: int = DEFAULT_CONNECTIONS,
) -> None:
    """Download the batch archives missing from ``download_dir``.

    The download threads share one HTTP client. If a batch fails after
    retries, or the user presses Ctrl-C, cancel pending downloads and stop
    active downloads at their next chunk. The next run reuses completed
    archives.
    """
    # Leftovers of an interrupted run. Partial downloads are never resumed.
    for stale in download_dir.glob("*.part"):
        stale.unlink()

    missing_batches = [
        index for index in range(len(batches)) if not batch_path(download_dir, index).exists()
    ]
    print(f"{len(batches)} batches, {len(batches) - len(missing_batches)} already downloaded")
    if not missing_batches:
        return

    # One progress bar for the received (compressed) bytes of all threads.
    progress = tqdm(unit="B", unit_scale=True, desc="download")
    progress_lock = threading.Lock()
    stop = threading.Event()

    def on_chunk(size: int) -> None:
        # Called in the download threads for every received chunk.
        if stop.is_set():
            raise _Cancelled()
        with progress_lock:
            progress.update(size)

    with make_client(connections) as client:
        executor = ThreadPoolExecutor(max_workers=connections)
        try:
            futures = [
                executor.submit(
                    download_batch,
                    client,
                    batches[index],
                    batch_path(download_dir, index),
                    on_chunk,
                )
                for index in missing_batches
            ]
            for done, future in enumerate(as_completed(futures), start=1):
                future.result()  # re-raises an error of the download thread
                progress.set_postfix_str(f"batches {done}/{len(missing_batches)}")
        except BaseException:
            # Stop the running downloads at their next chunk and drop the
            # queued ones, so the error (or Ctrl-C) takes effect quickly.
            stop.set()
            executor.shutdown(wait=True, cancel_futures=True)
            raise
        finally:
            progress.close()
        executor.shutdown()


# ---------------------------------------------------------------------------
# Phase 2: read archives, parse, write parquet
# ---------------------------------------------------------------------------


def read_archive(archive: Path, batch: list[dict]) -> Iterator[tuple[str, bytes]]:
    """Yield ``(file_id, content)`` for every file of ``batch`` in ``archive``.

    Each member is checked against the file metadata before it is yielded:
    its name must be ``<file_id>/<file_name>`` of a file in the batch, and its
    size and MD5 must match. After the last member, the set of members must
    be complete. Any problem raises ``ArchiveError``.

    Streaming mode (``r|gz``) yields members in archive order and keeps one
    member in memory at a time. Truncation or corruption can surface after
    earlier members have been yielded.
    """
    expected = {f"{file['file_id']}/{file['file_name']}": file for file in batch}
    seen = set()
    try:
        with tarfile.open(archive, mode="r|gz") as tar:
            for member in tar:
                # The GDC adds a MANIFEST.txt; directory entries carry no data.
                if member.name == "MANIFEST.txt" or not member.isfile():
                    continue
                file = expected.get(member.name)
                if file is None:
                    raise ArchiveError(f"{archive.name}: unexpected member {member.name}")
                if member.name in seen:
                    raise ArchiveError(f"{archive.name}: duplicate member {member.name}")

                content = tar.extractfile(member).read()
                if len(content) != file["file_size"]:
                    raise ArchiveError(
                        f"{archive.name}: {member.name} has {len(content)} bytes, expected {file['file_size']}"
                    )
                if hashlib.md5(content).hexdigest() != file["md5sum"]:
                    raise ArchiveError(f"{archive.name}: MD5 mismatch for {member.name}")

                seen.add(member.name)
                yield file["file_id"], content
    except (tarfile.TarError, EOFError, zlib.error, OSError) as error:
        # Truncated or corrupt archives end up here (gzip.BadGzipFile is an
        # OSError, a cut-off stream gives a ReadError or EOFError).
        raise ArchiveError(f"{archive.name}: cannot read archive ({error})") from error

    missing = expected.keys() - seen
    if missing:
        raise ArchiveError(f"{archive.name}: missing members {sorted(missing)}")


def write_parquet(
    batches: list[list[dict]],
    download_dir: Path,
    parquet_file: Path,
    parse: Callable[[dict, bytes], pa.Table],
    schema: pa.Schema,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Parse downloaded archives into one zstd-compressed Parquet file.

    Cast each table from ``parse(file, content)`` to ``schema`` before
    appending it to ``<parquet_file>.part``. Store ``metadata`` with the schema.

    An ``ArchiveError`` removes the affected archive so the next run downloads
    it again. A failure during parsing or writing removes the partial Parquet
    file. A successful write renames it and then removes the batch archives.
    """
    files_by_id = {file["file_id"]: file for batch in batches for file in batch}
    part = part_path(parquet_file)

    try:
        with pq.ParquetWriter(part, schema.with_metadata(metadata or {}), compression="zstd") as writer:
            for k, batch in enumerate(tqdm(batches, unit="batch", desc="parse")):
                archive = batch_path(download_dir, k)
                try:
                    for file_id, content in read_archive(archive, batch):
                        table = parse(files_by_id[file_id], content)
                        writer.write_table(table.cast(schema))
                except ArchiveError:
                    archive.unlink()
                    raise
    except BaseException:
        part.unlink(missing_ok=True)
        raise

    os.replace(part, parquet_file)

    for k in range(len(batches)):
        batch_path(download_dir, k).unlink(missing_ok=True)
    return parquet_file


def build_parquet(
    files: list[dict],
    dataset: str,
    parse: Callable[[dict, bytes], pa.Table],
    schema: pa.Schema,
    connections: int = DEFAULT_CONNECTIONS,
) -> Path:
    """Download ``files`` and write them to ``data/python/parquet/<dataset>.parquet``.

    Reuse an existing Parquet file if present. Otherwise, batch and download
    the files and record the GDC release and download date in the output.
    """
    parquet_file = paths.parquet_path(dataset)
    if parquet_file.exists():
        print(f"{parquet_file} exists, nothing to do")
        return parquet_file

    download_dir = paths.downloads_dir(dataset)
    batches = make_batches(files)
    download_batches(batches, download_dir, connections)

    metadata = {
        "gdc_data_release": data_release(),
        "download_date": datetime.date.today().isoformat(),
    }
    write_parquet(batches, download_dir, parquet_file, parse, schema, metadata)

    # The download directory is empty now; remove it as well.
    download_dir.rmdir()
    return parquet_file
