# euptfv2 predictions with quantiles for src/ai4sh/euptf.py (Szabo, Weynants & Weber 2021, GMD 14: 151-175).
#
# Usage: Rscript --vanilla euptf2_predict.R in.csv out.csv info.csv "0.05,0.5,0.95" "THS,FC,WP,AWC,KS,VG"
#
# in.csv: OBS_ID, USSAND, USSILT, USCLAY (USDA, %), DEPTH_M (mean depth, cm), optional OC, BD, CACO3, PH_H2O, CEC
#         (NA = not available for that row).
# Per row the optional predictors present select the row of suggested_PTF (euptf2), which gives the PTF per target.
# out.csv (long): OBS_ID, target, param, ptf, stat (pred | pXX), value. VG params: THS, THR, ALP (1/cm), N.
# info.csv: R and euptf2 versions, PTF used per predictor combination and target.
#
# Package library: environment variable EUPTF2_LIB (set by euptf.py) is put first on .libPaths().
#
# Created 17 Dec 2026, Thomas Gumbricht

lib <- Sys.getenv("EUPTF2_LIB")
if (nzchar(lib)) .libPaths(c(path.expand(lib), .libPaths()))

suppressPackageStartupMessages(library(euptf2))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 5) stop("usage: euptf2_predict.R in.csv out.csv info.csv quantiles targets")

in_csv <- args[1]; out_csv <- args[2]; info_csv <- args[3]
quantiles <- as.numeric(strsplit(args[4], ",")[[1]])
targets <- strsplit(args[5], ",")[[1]]

q_label <- function(q) sprintf("p%02d", round(q * 100))

df <- read.csv(in_csv, stringsAsFactors = FALSE)

required <- c("USSAND", "USSILT", "USCLAY", "DEPTH_M")
optional <- c("OC", "BD", "CACO3", "PH_H2O", "CEC")   # order as in suggested_PTF$Predictor_variables
optional_in <- intersect(optional, names(df))

data(suggested_PTF, package = "euptf2")
sug <- as.data.frame(suggested_PTF)

# Predictor combination per row (optional predictors present, in suggested_PTF order)
combo <- apply(df[, optional_in, drop = FALSE], 1, function(r) {
  present <- optional_in[!is.na(r)]
  paste(c(required, optional[optional %in% present]), collapse = "+")
})
if (length(optional_in) == 0) combo <- rep(paste(required, collapse = "+"), nrow(df))

out <- list(); info <- list()

for (cmb in unique(combo)) {

  rows <- which(combo == cmb)
  sug_row <- which(sug$Predictor_variables == cmb)
  if (length(sug_row) != 1) stop(paste("no suggested_PTF row for", cmb))

  vars <- strsplit(cmb, "\\+")[[1]]
  sub <- df[rows, vars, drop = FALSE]
  ids <- df$OBS_ID[rows]
  n <- length(rows)

  # euptf2 1.0.0 fails on a single row for VG (colnames on a vector): pad with a copy, results [1:n] only
  if (n == 1) sub <- sub[c(1, 1), , drop = FALSE]

  for (tg in targets) {

    ptf <- sug[sug_row, tg]
    info[[length(info) + 1]] <- data.frame(predictors = cmb, target = tg, ptf = ptf, n = n)

    pred <- suppressWarnings(euptfFun(ptf = ptf, predictor = sub, target = tg, query = "predictions"))
    qnt <- suppressWarnings(euptfFun(ptf = ptf, predictor = sub, target = tg, query = "quantiles",
                                     quantiles = quantiles))

    if (tg %in% c("VG", "MVG")) {

      params <- if (tg == "VG") c("THS", "THR", "ALP", "N") else c("THS", "THR", "ALP", "N", "K0", "L")

      for (pa in params) {

        col <- paste(pa, ptf, sep = "_")
        out[[length(out) + 1]] <- data.frame(OBS_ID = ids, target = tg, param = pa, ptf = ptf, stat = "pred",
                                             value = pred[[col]][1:n])

        qm <- as.data.frame(qnt[[col]])
        qcols <- grep("quantile", names(qm), value = TRUE)

        for (i in seq_along(quantiles)) {
          out[[length(out) + 1]] <- data.frame(OBS_ID = ids, target = tg, param = pa, ptf = ptf,
                                               stat = q_label(quantiles[i]), value = qm[[qcols[i]]][1:n])
        }
      }

    } else {

      col <- paste(tg, ptf, sep = "_")
      out[[length(out) + 1]] <- data.frame(OBS_ID = ids, target = tg, param = tg, ptf = ptf, stat = "pred",
                                           value = pred[[col]][1:n])

      qcols <- grep(paste0("^", col, "_quantile"), names(qnt), value = TRUE)

      for (i in seq_along(quantiles)) {
        out[[length(out) + 1]] <- data.frame(OBS_ID = ids, target = tg, param = tg, ptf = ptf,
                                             stat = q_label(quantiles[i]), value = qnt[[qcols[i]]][1:n])
      }
    }
  }
}

write.csv(do.call(rbind, out), out_csv, row.names = FALSE)

info_df <- do.call(rbind, info)
info_df$r_version <- paste(R.version$major, R.version$minor, sep = ".")
info_df$euptf2_version <- as.character(packageVersion("euptf2"))
write.csv(info_df, info_csv, row.names = FALSE)

cat("euptf2: ", nrow(df), " rows, ", length(unique(combo)), " predictor combination(s)\n", sep = "")
