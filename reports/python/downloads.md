# Full download of the GDC datasets (step A1)

- Date: 2026-12-10
- GDC release: Data Release 46.0 - August 10, 2026 (as recorded in the parquet metadata)
- Machine: 6-core desktop, 16 GB RAM, gigabit Ethernet, NVMe SSD
- Settings: defaults (16 connections, batches of about 50 MB raw)

Commands, one after the other, from the repository root:

```bash
uv run python -m dragon_brca.download methylation
uv run python -m dragon_brca.download expression
```

## Measurements

| | methylation | expression |
|---|---|---|
| GDC files | 895 | 1,231 |
| batches (archives) | 240 | 103 |
| phase 1, download | 278 s | 82 s |
| wire bytes (sum of the archives) | 4.63 GB (4,633,756,446 B) | 1.28 GB (1,280,269,299 B) |
| mean download rate | 16.7 MB/s | 15.7 MB/s |
| phase 2, parse and write | 198 s | 74 s |
| parquet size | 4.63 GB (4,633,398,790 B) | 1.61 GB (1,607,516,760 B) |
| rows | 435,352,165 | 74,677,384 |
| distinct `file_id` | 895 | 1,231 |
| peak RSS | 604 MiB | 357 MiB |
| network errors retried | 0 (final run) | 5 (all recovered on attempt 2) |
| truncated archives found in phase 2 | 0 | 2 (re-downloaded by re-running) |

How the numbers were measured. The command ran under a small wrapper script. The
wrapper timestamped the output, used the first `parse` progress line as the start of
phase 2, and sampled the total size of `batch-*.tar.gz` every 2 s. All archives exist
at the end of phase 1 and are only deleted after phase 2, so the largest sample is
the total size of the archives. Peak RSS is `ru_maxrss` of the child processes
(`getrusage(RUSAGE_CHILDREN)`). Phase 1 starts after the file query (about 2 s).
Phase 2 includes the short `/status` request for the release name.

For expression, phase 1 is from the first run and phase 2 from the third (see the
notes below). Wire bytes are the size of the complete set of 103 valid archives.

## Sanity checks

Checked with a lazy polars scan (streaming engine):

- Rows per file are constant: 486,427 for every methylation file and 60,664 for
  every expression file. The row count equals files x rows per file.
- Null fraction: methylation `beta` 15.6% (probes masked by SeSAMe). Expression
  `tpm_unstranded` 0.0066%, which is exactly the 4 `N_*` STAR counter rows per file.
- `sample_type` per file:
  - methylation: Primary Tumor 793, Solid Tissue Normal 97, Metastatic 5
  - expression: Primary Tumor 1,111, Solid Tissue Normal 113, Metastatic 7
- `sex_at_birth` per file:
  - methylation: female 885, male 9, null 1
  - expression: female 1,217, male 13, null 1
- Distinct cases: 791 (methylation) and 1,095 (expression).
- Parquet key-value metadata is present in both files (`gdc_data_release`,
  `download_date`). The row groups match the files: one per GDC file.
- `data/python/downloads/` is empty afterwards, and no `.part` files are left.

## Notes

- **Dropped connections.** The GDC sometimes closes a connection without sending a
  response (`httpx.RemoteProtocolError: Server disconnected without sending a
  response`). This happened at the start of the run, in the middle of it, and
  also for a single request on its own. Before the fix, two of three fresh
  methylation runs stopped this way within 4 s. `download_batch` now retries
  network errors (`httpx.TransportError`) up to 3 attempts per batch. After that,
  every such error was recovered on the second attempt. Re-running remains the
  fallback.
- **Truncated archives.** In the first expression run, two archives (`batch-86`,
  `batch-91`) were saved without any HTTP error but ended early. tarfile reported
  "unexpected end of data". Phase 2 caught each one, deleted the archive and stopped.
  Because phase 2 stops at the first bad archive, it took two re-runs to find both.
  Each re-run downloaded only the missing batch and then parsed all archives again.
  The remaining 102 archives passed `gzip -t` and `tar -t`. Possible improvement:
  check each archive (read it through once) right after its download in phase 1,
  and retry it there, so a truncated archive needs no re-run.
- **Throughput.** About 16 MB/s with 16 connections, roughly an eighth of gigabit.
  The GDC's speed per connection limits the download, not the local link. The last
  few batches of a run download more slowly, because fewer connections are still
  active.
- **Sizes.** The methylation parquet is about as large as the gzipped downloads
  (float64 betas compress poorly). The expression parquet is 1.26 times as large
  as its downloads.
- **Memory.** Peak RSS stays below 0.6 GB. Phase 2 holds one file (and its parsed
  table) at a time.
