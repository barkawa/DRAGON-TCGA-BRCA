# DRAGON reproduction

The pooled TCGA-BRCA network and paper comparison completed on 2026-11-18.
The starting reference was release `v1.0.1`, commit
`6f34abbc97784cc495a6031859d6941803c35308`. The local Conda environment used R
4.2.0, Python 3.9.0, and netZooPy 0.8.1.

All 885 methylation and 1,217 STAR RNA-seq assay files were reused from the
shared cache after checking their GDC manifest sizes and MD5s. The run fetched
GDC manifest and clinical metadata, the HM450 hg38/GENCODE v36 probe annotation,
the Lambert transcription factor list, and the PanCancerAtlas subtype table
packaged by TCGAbiolinks at commit `f43e902d183671b165ff1eec94271c7e9b9719c9`.

The manifests came from GDC Data Release 46.0 (August 10, 2026). GDC now exposes
`sex_at_birth` for cohort selection. The current paired join has 775 samples
before excluding five metastatic samples, compared with 770 before that
exclusion in the reference script. The resulting analysis has 770 distinct
primary tumor samples. The paper reports 765, and its archived code release
does not provide a frozen specimen list or complete edge list. See the
[GDC release](https://api.gdc.cancer.gov/status), [GDC API fields](https://docs.gdc.cancer.gov/API/Users_Guide/Appendix_A_Available_Fields/), and [archived reference](https://zenodo.org/records/7336963).

## Comparison with the paper

| Metric | Paper | Corrected p-values | Original script order |
| --- | ---: | ---: | ---: |
| Paired primary tumors | 765 | 770 | 770 |
| Methylation variables after QC | 1,557 | 1,557 | 1,557 |
| Expression variables after QC | 1,311 | 1,311 | 1,311 |
| Genes in both layers | 1,280 | 1,280 | 1,280 |
| Undirected edges, FDR < 0.005 | 3,631 | 3,141 | 3,448 |
| Connected nodes, FDR < 0.005 | 2,106 | 2,097 | 2,093 |
| Connected methylation nodes | 1,168 | 1,193 | 1,163 |
| Connected expression nodes | 938 | 904 | 930 |
| Cross-layer edges, FDR < 0.05 | 769 | 683 | 838 |
| Same-gene cross-layer edges, FDR < 0.05 | 333 | 324 | 340 |
| Positive / negative same-gene edges | 26 / 307 | 25 / 299 | 27 / 313 |
| Signed Table 3 neighbors recovered | 43 | 32 | 37 |

The feature counts agree, and the two runs recover the negative association
between ZFP57 expression and its own promoter methylation. The fitted partial
correlation is −0.253, compared with −0.25 in the paper. The cohort and edge
counts differ. See [Figure 5 and Table 3 in the paper](../../../dragon.pdf).

The two runs produced byte-identical input and partial correlation matrices.
The original reference passes the expression layer size first during p-value
estimation, although the correlation matrix places methylation first. The
corrected run uses methylation first. The legacy run keeps the original order
for comparison. Both fits gave shrinkage parameters 0.05709 for methylation
and 0.03147 for expression.

## Outputs and memory

- `data/processed/Pooled5/` contains the corrected network matrices and its
  `paper_comparison.json`.
- `data/processed/Pooled5-legacy-order/` contains the original-order results and
  comparison.
- Preprocessing peaked at 423 MiB RSS and took 920 seconds. The corrected fit
  peaked at 729 MiB RSS and took 249 seconds. The legacy fit took 204 seconds
  and stayed below the corrected fit's measured maximum. Stages ran in sequence
  with one numerical thread. The guard based its start check on Linux
  `MemAvailable` and applied a 2 GiB virtual address-space limit per process.
  See [preprocessing log](preprocessing.log) and [inference log](inference.log).

This execution covered reference preprocessing, model fitting, and network
comparison. The separate figure, enrichment, and community scripts remain
available through `runPostprocessing.sh`.
