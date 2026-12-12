"""Download external datasets as Parquet files.

The assay downloaders fetch GDC files in batches. ``methylation`` stores
450K SeSAMe beta values, and ``expression`` stores STAR counts, TPM, and
FPKM. Both tables use long format.

The smaller datasets each come from one download or query.

- ``clinical`` holds GDC demographics per case.
- ``probe_annotation`` maps 450K probes to hg38 positions and nearby genes
  from GENCODE v36.
- ``tf_names`` lists human transcription factors from Lambert et al. (2018).
- ``subtypes`` holds PanCancer Atlas subtype labels from TCGAbiolinks.

Run a downloader with ``python -m dragon_brca.download <dataset>``."""
