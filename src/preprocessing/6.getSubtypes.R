# PanCancerAtlas_subtypes() returns the pancan2018 object packaged by TCGAbiolinks.
output = "data/external/brcaTypes.tsv"
if (!file.exists(output)) {
  source_data = "data/external/pancan2018.rda"
  if (!file.exists(source_data)) {
    download.file(paste0("https://raw.githubusercontent.com/BioinformaticsFMRP/TCGAbiolinks/",
                         "f43e902d183671b165ff1eec94271c7e9b9719c9/R/sysdata.rda"), source_data, mode="wb")
  }
  tables = new.env(parent=emptyenv())
  load(source_data, envir=tables)
  brcaTypes = subset(tables$pancan2018, cancer.type == "BRCA")
  brcaTypes$shortID = substr(brcaTypes$pan.samplesID, 1, 16)
  write.table(brcaTypes, output, sep="\t", row.names=FALSE, quote=FALSE)
}
