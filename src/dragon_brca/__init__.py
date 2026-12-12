"""Download TCGA-BRCA datasets and fit DRAGON networks.

``paths`` resolves data directories under ``data/python/``. Call
``resources.set_thread_limits()`` before loading numerical libraries.

Run ``python -m dragon_brca.download <dataset>`` to fetch a dataset.
The downloaders use ``http`` for individual files and ``gdc`` for queries
and batch archives. ``model`` cleans the assay layers and fits the networks.
"""
