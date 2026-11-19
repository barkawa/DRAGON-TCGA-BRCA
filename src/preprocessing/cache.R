# Run from the repository root. Reuse the manifest across preprocessing steps
# so the cohort cannot change halfway through a run.
cached_manifest = function(path, query) {
  cached = file.exists(path)
  if (cached) {
    value = read.delim(path, stringsAsFactors = FALSE, check.names = FALSE)
  } else {
    value = force(query)
  }
  if (!"file_name" %in% names(value) && "filename" %in% names(value)) {
    names(value)[names(value) == "filename"] = "file_name"
  }
  if (!all(c("id", "file_name") %in% names(value)) || !nrow(value)) {
    stop("Manifest has no usable file records: ", path)
  }
  if (!cached) {
    dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
    write.table(value, path, sep = "\t", row.names = FALSE, quote = FALSE)
  }
  value
}

# Raw assay files must already be present in the shared cache.
cached_gdc_file = function(manifest, i, directory) {
  name_column = intersect(c("file_name", "filename"), names(manifest))[1]
  if (is.na(name_column)) stop("Manifest has no filename column")
  id = as.character(manifest$id[i])
  path = file.path(directory, id, as.character(manifest[[name_column]][i]))
  valid = file.exists(path) && file.info(path)$size > 0
  size_column = intersect(c("file_size", "size"), names(manifest))[1]
  if (valid && !is.na(size_column)) {
    valid = file.info(path)$size == as.numeric(manifest[[size_column]][i])
  }
  md5_column = intersect(c("md5", "md5sum"), names(manifest))[1]
  if (valid && !is.na(md5_column)) {
    valid = identical(unname(tools::md5sum(path)),
                      as.character(manifest[[md5_column]][i]))
  }
  if (valid) {
    message("Reusing ", path)
    return(setNames(path, id))
  }
  stop("Required cached assay file is missing or failed validation: ", path, call. = FALSE)
}
