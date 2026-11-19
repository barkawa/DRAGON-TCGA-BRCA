source("src/preprocessing/cache.R")
library(data.table)

ge_manifest = cached_manifest("data/external/TCGA_BRCA_gene_expression_manifest.txt",
                              stop("Run fetch_metadata.py to supply the expression manifest"))
tfList = read.table("data/external/TF_names_v_1.01.txt")[, 1]

# Read each STAR table once for both TPMs and raw counts. Join on Ensembl ID
# so a gene symbol shared by multiple Ensembl records remains distinguishable.
samples = lapply(seq_len(nrow(ge_manifest)), function(i) {
  if (i %% 50 == 0) message("Expression file ", i, "/", nrow(ge_manifest))
  path = file.path("data/external/tcga_BRCA_gene_expression", ge_manifest$id[i], ge_manifest$file_name[i])
  expression = fread(path, skip="gene_id", sep="\t", header=TRUE, nThread=1,
                     select=c("gene_id", "gene_name", "tpm_unstranded", "unstranded"))
  expression = expression[gene_name %in% tfList]
  stopifnot(nrow(expression) > 0, !anyDuplicated(expression$gene_id))
  expression
})
first = samples[[1]][, .(gene_id, gene_name)]
genes = sort(unique(unlist(lapply(samples, `[[`, "gene_id"))))
labels = first$gene_name[match(genes, first$gene_id)]
write_expression = function(column, path) {
  values = vapply(samples, function(sample) {
    as.numeric(sample[[column]][match(genes, sample$gene_id)])
  }, numeric(length(genes)))
  colnames(values) = ge_manifest$id
  table = data.frame(gene_id=genes, gene_name=labels, values, check.names=FALSE)
  write.table(table, path, sep="\t", row.names=FALSE, quote=FALSE)
}
write_expression("tpm_unstranded", "data/interim/gene_expression.tsv")
write_expression("unstranded", "data/interim/gene_expression_unstranded_raw.tsv")
