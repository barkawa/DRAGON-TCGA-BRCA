"""Downloaders: one module per external dataset, each ending in one parquet file.

GDC assay files (large, downloaded in parallel batches, see ``dragon_brca.gdc``):
    methylation       450K SeSAMe beta values, long format
    expression        STAR gene counts, TPM and FPKM, long format

Small datasets (one file or one query each, see ``common``):
    clinical          demographic data per case (GDC /cases)
    probe_annotation  450K probe positions and nearby genes (hg38, GENCODE v36)
    tf_names          Lambert et al. (2018) list of human transcription factors
    subtypes          PanCancer Atlas subtypes (PAM50) from TCGAbiolinks

Run them with ``python -m dragon_brca.download <dataset>`` (see ``__main__``).
"""
