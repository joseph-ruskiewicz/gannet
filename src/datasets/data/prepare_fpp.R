# Run from the repository root with Rscript prepare_fpp.R <directory of original .rda files>.
source_dir <- commandArgs(trailingOnly = TRUE)[1]
out <- "src/datasets/data"
read_series <- function(name) {
    env <- new.env()
    load(file.path(source_dir, paste0(name, ".rda")), envir = env)
    env[[name]]
}

# Round-trip the original doubles rather than shortening them for presentation.
for (name in c("a10", "elecequip", "uschange", "elecdemand", "gasoline")) {
    x <- as.matrix(read_series(name))
    stopifnot(!anyNA(x))
    file <- file.path(out, paste0(name, ".csv"))
    writeLines(apply(x, 1, function(row) paste(sprintf("%.17g", row), collapse = ",")), file)
    stopifnot(isTRUE(all.equal(as.numeric(as.matrix(read.csv(file, header = FALSE))), as.numeric(x), tolerance = 1e-15)))
}

t <- unclass(read_series("tourism"))
dates <- as.numeric(seq(as.Date("1998-01-01"), by = "quarter", length.out = 80))
stopifnot(length(t$Quarter) == 24320, all(unclass(t$Quarter) == rep(dates, 304)))
keys <- paste(t$State, t$Region, t$Purpose, sep = "\t")
starts <- seq(1, length(keys), 80)
stopifnot(identical(keys, rep(keys[starts], each = 80)), !anyNA(t$Trips))
rows <- vapply(starts, function(i) {
    paste(c(keys[i], sprintf("%.17g", t$Trips[i + 0:79])), collapse = "\t")
}, character(1))
writeLines(rows, file.path(out, "tourism.tsv"))
