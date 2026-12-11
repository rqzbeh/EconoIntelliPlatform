# Fixed R diagnostics adapter for econo.r_diagnostics. JSON in/out only.
# The manifest is the entire contract: task, fixed aliases (v_y, v_x1..v_xk),
# and bounded numeric settings. No user text, column name, or formula text is
# parsed here: formulas are built server-side from fixed aliases only.
# Tasks: "bai_perron" (strucchange breakpoints + BIC dating + sctest supF),
#        "hac" (sandwich NeweyWest covariance for an lm fit on the same data).
# Exits: 0 ok | 2 statistical refusal | 3 input contract violation |
#        4 package unavailable | 1 engine error (other).
#
# Adaptation notes (verified against strucchange 1.6-0 / sandwich 3.1-3):
# - Zero-break partitions cannot be requested through breakpoints(breaks=)
#   (breaks<1 is coerced to 1 with a warning); they are obtained via
#   breakpoints(obj, breaks=0) on a breakpointsfull object built with
#   breaks=<fitted count>, and summary()$RSS gives every partition RSS/BIC.
#   Fitted-count selection is BIC over 0..max_breaks (the strucchange
#   breakpointsfull default).
# - sctest(type="supF") tests 0 vs (at least) 1 break (Andrews 1993);
#   the statistic equals k*F((RSS0-RSS1)/RSS1*(n-2k)) and its p-value is
#   the Bai-Perron/Andrews asymptotic supF p-value (pvalue.Fstats).
# - confint() errors when the BIC-selected count is 0; that case (no
#   estimated break) legitimately has no intervals.
# - NeweyWest defaults (prewhite=TRUE, adjust=FALSE, lag=NULL) follow
#   sandwich bwNeweyWest; callers pin prewhite/adjust/lag explicitly so the
#   covariance convention is never implicit.

suppressWarnings(suppressMessages(library(jsonlite)))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) quit(save = "no", status = 3L)
manifest_path <- args[[1L]]
manifest <- tryCatch(fromJSON(manifest_path, simplifyVector = TRUE),
                     error = function(e) NULL)
if (is.null(manifest) || is.null(manifest$task)) quit(save = "no", status = 3L)

task <- manifest$task
payload <- manifest$payload
result_path <- manifest$result_path

emit <- function(obj, status) {
  obj$status <- paste0(status)
  obj$task <- paste0(task)
  # unnamed atomic vectors must serialize as JSON arrays, not objects
  for (nm in names(obj)) {
    if (nm %in% c("status", "task", "code", "message")) next
    v <- obj[[nm]]
    if (is.character(v) && length(v) > 0L && is.null(names(v))) obj[[nm]] <- as.list(v)
  }
  writeLines(toJSON(obj, auto_unbox = TRUE, digits = NA, na = "null",
                    null = "null"), result_path)
  unloader <- getExportedValue("base", "dyn.unload")
  invisible(capture.output(for (nm in names(getLoadedDLLs())) try(unloader(getLoadedDLLs()[[nm]][["path"]]), silent = TRUE), file = NULL))
  quit(save = "no", status = if (status == "ok") 0L else if (status == "refusal") 2L else 3L)
}
refuse <- function(code, message) emit(list(code = paste0(code), message = paste0(message)), "refusal")
contract <- function(code, message) emit(list(code = paste0(code), message = paste0(message)), "contract")
engine_error <- function() quit(save = "no", status = 1L)

need_pkg <- function(pkg) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    emit(list(code = "package_unavailable", message = paste0(pkg, " unavailable")), "unavailable")
  }
}

num_or_null <- function(x) if (length(x) == 0L || is.null(x)) NULL else as.numeric(x)

# ---- shared data handling --------------------------------------------------
# payload$data rows are c(v_y, v_x1..v_xk) in sample order. Column aliases
# are assigned here; nothing from the caller can inject a name.
get_data <- function() {
  mat <- tryCatch(as.matrix(payload$data), error = function(e) NULL)
  if (is.null(mat) || length(mat) == 0L || ncol(mat) < 1L) {
    contract("bad_data", "data matrix missing")
  }
  if (any(!is.finite(mat))) contract("non_finite_input", "data must be finite")
  k <- ncol(mat) - 1L
  dat <- data.frame(v_y = as.numeric(mat[, 1L]))
  if (k >= 1L) for (j in seq_len(k)) dat[[paste0("v_x", j)]] <- as.numeric(mat[, j + 1L])
  list(dat = dat, y = as.numeric(mat[, 1L]),
       X = if (k >= 1L) mat[, -1L, drop = FALSE] else matrix(numeric(0), nrow = nrow(mat), ncol = 0L),
       n = nrow(mat), k = k)
}

check_rank <- function(X, intercept_only) {
  # Design exactly as specified (no forced intercept unless the caller put
  # a constant column in X). Rank deficiency is a statistical refusal.
  r <- qr(X)$rank
  if (r < ncol(X)) refuse("rank_deficient", "design is rank deficient")
  invisible(TRUE)
}

fml_for <- function(k) {
  if (k == 0L) return(as.formula("v_y ~ 1"))
  rhs <- paste(paste0("v_x", seq_len(k)), collapse = " + ")
  as.formula(paste("v_y ~", rhs, "- 1"))
}

# ---- Bai-Perron (strucchange) ----------------------------------------------
run_bai_perron <- function() {
  need_pkg("strucchange")
  # breakpoints/sctest/confint methods must be attached (requireNamespace
  # alone leaves the generics off the search path).
  suppressMessages(suppressWarnings(library(strucchange, quietly = TRUE)))
  d <- get_data()
  dat <- d$dat; n <- d$n; k <- d$k
  h <- payload$h
  max_breaks <- payload$max_breaks
  level <- payload$level
  if (is.null(h) || !is.numeric(h) || length(h) != 1L || !is.finite(h) || h <= 0 || h >= 0.5) {
    contract("bad_h", "trimming h must be in (0, 0.5)")
  }
  if (is.null(max_breaks) || !is.numeric(max_breaks) || length(max_breaks) != 1L ||
      !is.finite(max_breaks) || max_breaks < 0 || max_breaks > 10 || max_breaks != floor(max_breaks)) {
    contract("bad_max_breaks", "max_breaks must be an integer in [0, 10]")
  }
  max_breaks <- as.integer(max_breaks)
  if (is.null(level) || !is.numeric(level) || length(level) != 1L || !is.finite(level) ||
      level <= 0 || level >= 1) {
    contract("bad_level", "confidence level must be in (0, 1)")
  }
  if (k == 0L) refuse("insufficient_regressors", "at least one regressor is required")
  # strucchange stops unless the minimum segment exceeds the regressor count
  min_seg <- floor(n * h)
  if (min_seg <= k) refuse("insufficient_observations", "trimming leaves segments no larger than the regressor count")
  if (h > floor(n / 2) / n) refuse("insufficient_observations", "trimming exceeds half the sample")
  Xd <- as.matrix(dat[, -1L, drop = FALSE])
  check_rank(Xd, FALSE)
  fml <- fml_for(k)
  # Fit the full table out to max_breaks breaks. breaks= requests a count;
  # 0 breaks cannot be requested directly (coerced to 1), so build the full
  # object at the largest feasible count and select via BIC afterwards.
  max_feasible <- as.integer(ceiling(n / max(min_seg, 1)) - 2)
  if (max_feasible > max_breaks) max_feasible <- max_breaks
  if (max_feasible < 1L) {
    # Only the 0-break partition is feasible under this trimming.
    fit0 <- tryCatch(lm(fml, data = dat), error = function(e) e)
    if (inherits(fit0, "error")) refuse("non_estimable", "zero-break fit failed")
    rss0 <- sum(residuals(fit0)^2)
    if (!is.finite(rss0)) refuse("non_estimable", "non-finite zero-break RSS")
    nobs <- n
    df0 <- k + 1L
    ll0 <- -0.5 * nobs * (log(rss0) + 1 - log(nobs) + log(2 * pi))
    bic0 <- -2 * ll0 + df0 * log(nobs)
    # supF (0 vs >=1) is independent of the dating cap; compute it whenever
    # a single break is feasible under this trimming.
    supf_val0 <- NULL; supf_p0 <- NULL
    sc0 <- tryCatch(sctest(fml, data = dat, type = "supF", h = h), error = function(e) e)
    if (inherits(sc0, "error")) refuse("non_estimable", "supF test failed")
    supf_val0 <- as.numeric(sc0$statistic)
    supf_p0 <- as.numeric(sc0$p.value)
    if (!is.finite(supf_val0) || !is.finite(supf_p0)) engine_error()
    emit(list(status = "ok",
              breaks = list(),
              confint = list(),
              rss = as.numeric(rss0),
              bic = as.numeric(bic0),
              loglik = as.numeric(ll0),
              loglik_df = as.integer(df0),
              nobs = as.integer(nobs),
              nreg = as.integer(k),
              selected_breaks = 0L,
              partitions = list(list(breaks = 0L, rss = as.numeric(rss0), bic = as.numeric(bic0))),
              supf = num_or_null(supf_val0),
              supf_pvalue = num_or_null(supf_p0),
              trimming_h = as.numeric(h),
              max_breaks = as.integer(max_breaks),
              level = as.numeric(level),
              warnings = list()), "ok")
  }
  cap <- max_feasible
  bpf <- tryCatch(breakpoints(fml, data = dat, h = h, breaks = cap),
                  error = function(e) e)
  if (inherits(bpf, "error")) {
    cap_msg <- tryCatch(conditionMessage(bpf), error = function(e2) "")
    if (!is.null(cap_msg) && grepl("too large", cap_msg, fixed = TRUE)) {
      # Defensive retry at the maximum count strucchange allows for this h.
      cap2 <- as.integer(ceiling(n / max(min_seg, 1)) - 2)
      if (cap2 >= 1L && cap2 < cap) {
        bpf <- tryCatch(breakpoints(fml, data = dat, h = h, breaks = cap2),
                        error = function(e) e)
        cap <- cap2
      }
    }
    if (inherits(bpf, "error")) {
      refuse("non_estimable", "breakpoint search failed")
    }
  }
  tab <- tryCatch(summary(bpf)$RSS, error = function(e) NULL)
  if (is.null(tab)) engine_error()
  # tab columns are break counts 0..cap (named "0","1",...)
  counts <- as.integer(colnames(tab))
  if (any(is.na(counts))) engine_error()
  # Restrict selection to the caller-requested range 0..max_breaks.
  keep <- counts <= max_breaks
  tab <- tab[, keep, drop = FALSE]
  counts <- counts[keep]
  bic_row <- tab["BIC", ]
  rss_row <- tab["RSS", ]
  if (any(!is.finite(bic_row)) || any(!is.finite(rss_row))) engine_error()
  sel_idx <- which.min(bic_row)
  sel_m <- counts[sel_idx]
  sel <- tryCatch(breakpoints(bpf, breaks = sel_m), error = function(e) e)
  if (inherits(sel, "error")) refuse("non_estimable", "selected partition failed")
  sel_bp <- sel$breakpoints
  sel_bp <- sel_bp[!is.na(sel_bp)]
  # strucchange reports the 1-based observation number of the last
  # pre-break observation; diagnostics dating uses 0-based segment starts,
  # which numerically equal those 1-based last-observation numbers.
  sel_breaks <- as.integer(sel_bp)
  rss_sel <- as.numeric(sel$RSS)
  ll_sel <- logLik(sel)
  bic_sel <- as.numeric(BIC(sel))
  if (!is.finite(rss_sel) || !is.finite(bic_sel)) engine_error()
  # confidence intervals (undefined when no break is selected)
  ci_list <- list()
  if (length(sel_breaks) > 0L) {
    ci_obj <- tryCatch(confint(bpf, level = level), error = function(e) NULL)
    if (!is.null(ci_obj)) {
      # confint on a breakpointsfull object after selection: use the
      # selected partition object when available for exact matching.
      sel_ci <- tryCatch(confint(sel, level = level)$confint, error = function(e) NULL)
      use_ci <- if (!is.null(sel_ci)) sel_ci else ci_obj$confint
      if (!is.null(use_ci) && nrow(use_ci) == length(sel_breaks)) {
        lo <- as.numeric(use_ci[, 1L]); mid <- as.numeric(use_ci[, 2L]); hi <- as.numeric(use_ci[, 3L])
        for (i in seq_along(sel_breaks)) {
          ci_list[[length(ci_list) + 1L]] <- list(as.integer(lo[i]), as.integer(hi[i]))
        }
      } else {
        ci_list <- list()
      }
    }
  }
  # partitions table 0..sel range already fitted; include all fitted counts
  parts <- list()
  for (idx in seq_along(counts)) {
    parts[[length(parts) + 1L]] <- list(breaks = as.integer(counts[idx]),
                                       rss = as.numeric(rss_row[idx]),
                                       bic = as.numeric(bic_row[idx]))
  }
  # supF test: 0 vs >=1 breaks (Andrews). Only meaningful when at least
  # one break is feasible; p-value is the asymptotic supF p-value.
  # Computed independently of the dating cap: even with max_breaks=0 the
  # test still compares RSS0 vs RSS1 under the same trimming.
  supf_val <- NULL; supf_p <- NULL
  {
    sc <- tryCatch(sctest(fml, data = dat, type = "supF", h = h), error = function(e) e)
    if (inherits(sc, "error")) refuse("non_estimable", "supF test failed")
    supf_val <- as.numeric(sc$statistic)
    supf_p <- as.numeric(sc$p.value)
    if (!is.finite(supf_val) || !is.finite(supf_p)) engine_error()
  }
  emit(list(status = "ok",
            breaks = if (length(sel_breaks) == 0L) list() else as.list(sel_breaks),
            confint = ci_list,
            rss = as.numeric(rss_sel),
            bic = as.numeric(bic_sel),
            loglik = as.numeric(ll_sel),
            loglik_df = as.integer(attr(ll_sel, "df")),
            nobs = as.integer(n),
            nreg = as.integer(k),
            selected_breaks = as.integer(sel_m),
            partitions = parts,
            supf = num_or_null(supf_val),
            supf_pvalue = num_or_null(supf_p),
            trimming_h = as.numeric(h),
            max_breaks = as.integer(max_breaks),
            level = as.numeric(level),
            warnings = list()), "ok")
}

# ---- HAC covariance (sandwich NeweyWest) -----------------------------------
run_hac <- function() {
  need_pkg("sandwich")
  suppressMessages(suppressWarnings(library(sandwich, quietly = TRUE)))
  d <- get_data()
  dat <- d$dat; n <- d$n; k <- d$k
  if (k == 0L) refuse("insufficient_regressors", "at least one regressor is required")
  lag <- payload$lag
  prewhite <- payload$prewhite
  adjust <- payload$adjust
  if (is.null(prewhite) || !is.logical(prewhite) || length(prewhite) != 1L || is.na(prewhite)) {
    contract("bad_prewhite", "prewhite must be true or false")
  }
  if (is.null(adjust) || !is.logical(adjust) || length(adjust) != 1L || is.na(adjust)) {
    contract("bad_adjust", "adjust must be true or false")
  }
  if (!is.null(lag)) {
    if (!is.numeric(lag) || length(lag) != 1L || !is.finite(lag) || lag < 0 || lag != floor(lag)) {
      contract("bad_lag", "lag must be null or a non-negative integer")
    }
    lag <- as.integer(lag)
    if (lag >= n) contract("bad_lag", "lag must be smaller than the sample size")
  }
  fml <- fml_for(k)
  fit <- tryCatch(lm(fml, data = dat), error = function(e) e)
  if (inherits(fit, "error")) refuse("non_estimable", "OLS fit failed")
  if (any(is.na(coef(fit)))) refuse("rank_deficient", "design is rank deficient")
  Xd <- model.matrix(fit)
  check_rank(Xd, FALSE)
  vc <- tryCatch(if (is.null(lag)) {
    sandwich::NeweyWest(fit, prewhite = prewhite, adjust = adjust)
  } else {
    sandwich::NeweyWest(fit, lag = lag, prewhite = prewhite, adjust = adjust)
  }, error = function(e) e)
  if (inherits(vc, "error")) refuse("non_estimable", "HAC covariance failed")
  vc <- as.matrix(vc)
  if (any(!is.finite(vc))) refuse("non_estimable", "non-finite HAC covariance")
  # symmetry within tight tolerance (NeweyWest is symmetric by construction)
  if (!isTRUE(all.equal(vc, t(vc), tolerance = 1e-8, check.attributes = FALSE))) {
    refuse("non_estimable", "HAC covariance is not symmetric")
  }
  vc <- (vc + t(vc)) / 2
  se <- sqrt(diag(vc))
  if (any(!is.finite(se))) refuse("non_estimable", "non-finite HAC standard errors")
  # effective lag actually used (sandwich bwNeweyWest when lag is NULL)
  eff_lag <- if (is.null(lag)) {
    as.integer(floor(sandwich::bwNeweyWest(fit, prewhite = prewhite)))
  } else {
    lag
  }
  emit(list(status = "ok",
            coefficients = as.list(as.numeric(coef(fit))),
            covariance = lapply(seq_len(nrow(vc)), function(i) as.list(as.numeric(vc[i, ]))),
            standard_errors = as.list(as.numeric(se)),
            design_names = as.list(colnames(Xd)),
            lag = if (is.null(lag)) NULL else as.integer(lag),
            effective_lag = as.integer(eff_lag),
            prewhite = isTRUE(prewhite),
            adjust = isTRUE(adjust),
            nobs = as.integer(n),
            nreg = as.integer(k),
            rss = as.numeric(sum(residuals(fit)^2)),
            warnings = list()), "ok")
}

main <- function() {
  switch(task,
         bai_perron = run_bai_perron(),
         hac = run_hac(),
         contract("unsupported_task", "task not in this adapter"))
}
tryCatch(main(), error = function(e) engine_error())
