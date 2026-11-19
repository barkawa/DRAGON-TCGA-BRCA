source("src/preprocessing/cache.R")

ge_manifest = cached_manifest("data/external/TCGA_BRCA_gene_expression_manifest.txt",
                              stop("Run fetch_metadata.py to supply the cohort manifest"))
for (i in seq_len(nrow(ge_manifest))) {
  cached_gdc_file(ge_manifest, i, "data/external/tcga_BRCA_gene_expression")
}
