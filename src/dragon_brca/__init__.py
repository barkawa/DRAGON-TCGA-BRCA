"""Python port of the DRAGON TCGA-BRCA pipeline.

Modules:
    paths      where data lives (everything under data/python/)
    resources  thread limits from the number of physical CPU cores
    http       plain file downloads
    gdc        GDC API: file queries, batched archive downloads, archive reading
    download   one downloader per external dataset (CLI: python -m dragon_brca.download)
"""
