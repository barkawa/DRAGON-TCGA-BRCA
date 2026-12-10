"""GDC API: file queries, batched archive downloads and archive reading.

A GDC file dataset (methylation, expression) becomes one parquet file in
three steps, which ``build_parquet()`` runs in order:

1. **Batch.** The files (from ``query_files()``), sorted by file_id, are
   grouped into batches of about ``BATCH_TARGET_BYTES`` raw bytes.
2. **Download (phase 1).** Each batch is fetched with one ``POST /data``
   request, which returns a gzipped tar archive. Many batches download in
   parallel, because the GDC limits the speed of each single connection.
   Each archive is written to ``batch-<k>.tar.gz.part`` and renamed to
   ``batch-<k>.tar.gz`` when complete. Archives that already exist are
   skipped: that is how an interrupted run resumes.
3. **Parse and write (phase 2).** The archives are read one after another.
   Every member is checked (size, MD5, complete member set), parsed by a
   dataset-specific callback into a PyArrow table, and appended to one
   parquet file. When all archives are done, the parquet file gets its final
   name and the archives are deleted.

A dataset module only has to provide the query filters and fields, a parse
callback and the output schema::

    files = gdc.query_files(FILTERS, FIELDS)
    gdc.build_parquet(files, "methylation", parse_file, SCHEMA)

where ``parse_file(file, content)`` gets one file's metadata (a dict as
returned by ``query_files``) and its raw bytes, and returns a table with the
columns of ``SCHEMA``.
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

# Raw (uncompressed) size a batch aims for. About 4 methylation or 12
# expression files. Larger batches mean fewer requests; smaller batches mean
# less work lost when a download is interrupted. To be tuned in a benchmark.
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
    """An HTTP client for the GDC API, allowing ``connections`` parallel connections.

    One client is shared by all download threads (httpx clients are
    thread-safe); it keeps a pool of open connections.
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
    """All hits of a GDC search endpoint (``files``, ``cases``, ...), paged.

    ``filters`` is a GDC filter in JSON form, for example
    ``{"op": "in", "content": {"field": "cases.project.project_id",
    "value": ["TCGA-BRCA"]}}``. Each hit is a (nested) dict with the requested
    fields. ``sort`` (for example ``"file_id:asc"``) must name a field that
    identifies a hit; a fixed order keeps the pages from overlapping.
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
            data = result["data"]
            hits.extend(data["hits"])
            if not data["hits"] or len(hits) >= data["pagination"]["total"]:
                return hits


def query_files(filters: dict, fields: list[str]) -> list[dict]:
    """All files matching ``filters``, with ``fields`` plus ``REQUIRED_FILE_FIELDS``."""
    all_fields = REQUIRED_FILE_FIELDS + [f for f in fields if f not in REQUIRED_FILE_FIELDS]
    return query("files", filters, all_fields, sort="file_id:asc")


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

# A string type whose values are stored once in a dictionary and referenced by
# small integer indices. A file's metadata repeats on each of its ~486k rows,
# so this makes the repetition almost free, in memory and on disk.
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
    """Put the metadata columns of ``file`` in front of ``table``.

    Every metadata column holds the same value on all rows. It is built as a
    dictionary array: a dictionary with that one value, and an index (0) per
    row.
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
    """Group files, sorted by file_id, into batches of about ``target_bytes``.

    Files are added to the current batch until the next file would push it
    over ``target_bytes``; then a new batch starts. A single file larger than
    ``target_bytes`` gets a batch of its own.

    Sorting makes the batches reproducible: the same file list always gives
    the same batches, so ``batch-<k>`` means the same files in every run, and
    a resumed run can reuse the archives of an earlier one.
    """
    batches = []
    current = []
    current_bytes = 0
    for file in sorted(files, key=lambda f: f["file_id"]):
        if current and current_bytes + file["file_size"] > target_bytes:
            batches.append(current)
            current = []
            current_bytes = 0
        current.append(file)
        current_bytes += file["file_size"]
    if current:
        batches.append(current)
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

    ``POST /data`` with several ids returns a tar.gz holding
    ``<file_id>/<file_name>`` for each file, plus a ``MANIFEST.txt``. It is
    sent in chunks without a total length, so it cannot be resumed; an
    interrupted batch is downloaded again from the start.

    A network error (``httpx.TransportError``) is retried up to
    ``DOWNLOAD_ATTEMPTS`` times in total. The GDC now and then closes a
    connection without sending a response, typically right at the start of a
    run when many requests open at once; without a retry, one such hiccup
    stops the whole run.

    ``"compress": true`` is needed for batches of a single file: without it,
    the GDC sends that file as it is instead of an archive.
    """
    ids = [file["file_id"] for file in batch]
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            with client.stream("POST", "/data", json={"ids": ids, "compress": True}) as response:
                return save_response(response, dest, on_chunk)
        except httpx.TransportError as error:
            # Network-level failures only (dropped connection, timeout);
            # HTTP error statuses are not retried. save_response has already
            # deleted the .part file, so the next attempt starts from scratch.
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
    """Phase 1: download all batches that are not yet in ``download_dir``.

    Runs ``connections`` downloads in parallel threads that share one HTTP
    client. If any download fails (or the user presses Ctrl-C), the other
    threads are stopped and the error is raised; the completed archives stay,
    so the next run continues where this one stopped. Each batch retries
    network errors a few times (see ``download_batch``); anything beyond that
    is handled by re-running.
    """
    # Leftovers of an interrupted run. Partial downloads are never resumed.
    for stale in download_dir.glob("*.part"):
        stale.unlink()

    missing = [k for k in range(len(batches)) if not batch_path(download_dir, k).exists()]
    print(f"{len(batches)} batches, {len(batches) - len(missing)} already downloaded")
    if not missing:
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
                executor.submit(download_batch, client, batches[k], batch_path(download_dir, k), on_chunk)
                for k in missing
            ]
            for done, future in enumerate(as_completed(futures), start=1):
                future.result()  # re-raises an error of the download thread
                progress.set_postfix_str(f"batches {done}/{len(missing)}")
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

    The archive is read as a stream (mode ``r|gz``): members come in archive
    order, and only one member is in memory at a time. A truncated or corrupt
    gzip is only noticed when the reader reaches the damaged part, so a
    caller may already have received some members when the error comes.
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
    """Phase 2: parse all downloaded archives into one parquet file.

    For every validated file, ``parse(file, content)`` returns a table with
    the columns of ``schema`` (it is cast to ``schema``, so e.g. int64 values
    become int32). The tables are appended to ``<parquet_file>.part`` with
    zstd compression; ``metadata`` is stored as parquet key-value metadata.

    If an archive is bad, it is deleted and ``ArchiveError`` is raised; the
    next run downloads that batch again. In any error the ``.part`` file is
    deleted, so a parquet file with the final name is always complete. Only
    after the rename are the archives deleted.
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

    Runs batching, phase 1 and phase 2 (see the module docstring). Does
    nothing if the parquet file already exists. The parquet metadata records
    the GDC data release and the download date.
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
