source("src/preprocessing/cache.R")
library(data.table)
library(dplyr)

probeMap = read.table("data/processed/PromoterProbeMap450K.txt",sep="\t", header = T)
names(probeMap) = c("probeID","gene","distToTSS")
allGenes = unique(probeMap[,2])

# sanity check, should be empty
doubleGenes = allGenes[grep(";",allGenes)] 
doubleGenes

# Calculate average beta values per gene
# from Lambert SA, Jolma A, Campitelli LF, Das PK, Yin Y, Albu M, Chen X, Taipale J, Hughes TR, Weirauch MT.(2018) 
# The Human Transcription Factors. Cell. 172(4):650-665. doi: 10.1016/j.cell.2018.01.029. Review.
# use download here
if (!file.exists("data/external/TF_names_v_1.01.txt")) {
  download.file('https://humantfs.ccbr.utoronto.ca/download/v_1.01/TF_names_v_1.01.txt',
                destfile = "data/external/TF_names_v_1.01.txt")
}

tfList = read.table("data/external/TF_names_v_1.01.txt")[,1]
tfGenes = intersect(allGenes,tfList)

length(tfList)
length(tfGenes)

tfProbes = probeMap[probeMap[,2] %in% tfGenes,1]
length(tfProbes)

# Keep the reference left join's probe order from the first sample.
ge_manifest = cached_manifest("data/external/TCGA_BRCA_methylation_manifest.txt",
                              stop("Run fetch_metadata.py to supply the methylation manifest"))
read_betas = function(i) {
  path = file.path("data/external/tcga_BRCA_methylation", ge_manifest$id[i], ge_manifest$file_name[i])
  data = fread(path, header=FALSE, col.names=c("probeID", "beta"), nThread=1)
  data[probeID %in% tfProbes]
}

first = read_betas(1)
stopifnot(nrow(first) > 0, !anyDuplicated(first$probeID))
betas = matrix(NA_real_, nrow=nrow(first), ncol=nrow(ge_manifest),
               dimnames=list(NULL, ge_manifest$id))
betas[, 1] = first$beta
for (i in seq_len(nrow(ge_manifest))[-1]) {
  if (i %% 50 == 0) message("Methylation file ", i, "/", nrow(ge_manifest))
  sample = read_betas(i)
  stopifnot(!anyDuplicated(sample$probeID))
  betas[, i] = sample$beta[match(first$probeID, sample$probeID)]
}
b = data.frame(probeID=first$probeID, betas, check.names=FALSE)
write.csv(b,"data/interim/all_betas.csv")
rm(betas)

# extract only the betas we want and calculate their mean
# This will need to be redone after batch correction if there is any to be done.
# No batch correction was needed; see notebooks/pcPlots.Rmd
betaMeans = matrix(NA,nrow = length(tfGenes), ncol = ncol(b)-1)
betaSDs = matrix(NA,nrow = length(tfGenes), ncol = ncol(b)-1)

for(i in 1:length(tfGenes))
{
  if(i %% 300 == 0) print(i)
  thisGene = tfGenes[i]
  theseProbes = probeMap %>% dplyr::filter(gene == thisGene) %>% dplyr::select(probeID) 
  theseBetas = b %>% dplyr::filter(probeID %in% theseProbes$probeID) %>% dplyr::select(-probeID)
  betaMeans[i,] = apply(theseBetas,2,mean,na.rm=T) # any probe that was missed just doesn't contribute to the average
  betaSDs[i,] = apply(theseBetas,2,sd,na.rm=T) 
}

betaMeansDF = data.frame(t(betaMeans))
colnames(betaMeansDF) = tfGenes
row.names(betaMeansDF) = names(b)[-1]
  
betaSDsDF = data.frame(t(betaSDs))
colnames(betaSDsDF) = tfGenes
row.names(betaSDsDF) = names(b)[-1]

# write to local file
write.table(betaMeansDF,file="data/interim/beta_means.txt",quote=T)
write.table(betaSDsDF,file="data/interim/beta_sds.txt",quote=T)


