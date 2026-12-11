# Fixed R adapter for econo.estimators.r_bridge.fit_r. JSON in/out only.
# The manifest is the entire contract: variant, aliased columns, settings.
# No user text is parsed as code or formula; engine formulas are built
# server-side from fixed aliases (v_y, v_x1..v_xk, s_1..s_m, e_1..e_N).
# Exits: 0 ok | 2 statistical refusal | 3 input contract violation |
#        4 package unavailable | 1 engine error (other).

suppressWarnings(suppressMessages(library(jsonlite)))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) quit(save = "no", status = 3L)
manifest_path <- args[[1L]]
manifest <- tryCatch(fromJSON(manifest_path, simplifyVector = TRUE),
                     error = function(e) NULL)
if (is.null(manifest) || is.null(manifest$variant_id)) quit(save = "no", status = 3L)

variant <- manifest$variant_id
payload <- manifest$payload
result_path <- manifest$result_path

emit <- function(obj, status) {
  obj$status <- paste0(status)
  obj$variant_id <- paste0(variant)
  # unnamed atomic vectors must serialize as JSON arrays, not objects:
  # force every character-vector field (except the scalar status fields)
  # through as.list()
  for (nm in names(obj)) {
    if (nm %in% c("status", "variant_id", "code", "message")) next
    v <- obj[[nm]]
    if (is.character(v) && length(v) > 0L && is.null(names(v))) obj[[nm]] <- as.list(v)
  }
  writeLines(toJSON(obj, auto_unbox = TRUE, digits = NA, na = "null",
                    null = "null"), result_path)
  # panelvar's native teardown crashes Rscript on exit (0xC0000005) after the
  # result is written; unload every loaded DLL first so quit() exits cleanly.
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

# ---- shared validation helpers -------------------------------------------
check_finite_matrix <- function(M, what) {
  if (any(!is.finite(M))) contract("non_finite_input", paste0(what, " must be finite"))
}

# ---- Tobit ---------------------------------------------------------------
run_tobit <- function() {
  need_pkg("AER")
  mat <- as.matrix(payload$data)          # cols: v_y, v_x1..v_xk
  check_finite_matrix(mat, "tobit data")
  lower <- payload$lower
  upper <- payload$upper
  if (is.null(lower) && is.null(upper)) contract("missing_censoring", "censoring bound required")
  if (!is.null(lower) && !is.null(upper) && !(lower < upper)) contract("bad_bounds", "lower < upper required")
  y <- mat[, 1L]
  X <- mat[, -1L, drop = FALSE]
  k <- ncol(X)
  n_left <- if (is.null(lower)) 0L else sum(y <= lower)
  n_right <- if (is.null(upper)) 0L else sum(y >= upper)
  n_cens <- n_left + n_right
  if (n_cens == 0L) refuse("censoring_degenerate", "no censored observations under declared bounds")
  if (n_cens >= length(y)) refuse("censoring_degenerate", "all observations censored")
  # rank check (intercept + regressors), refuse before fitting
  D <- cbind(1, X)
  if (qr(D)$rank < ncol(D)) refuse("rank_deficient", "design is rank deficient")
  dat <- data.frame(v_y = y)
  xnames <- character(0)
  if (k > 0L) {
    xnames <- paste0("v_x", seq_len(k))
    for (j in seq_len(k)) dat[[xnames[j]]] <- X[, j]
  }
  rhs <- if (k > 0L) paste(xnames, collapse = " + ") else "1"
  fml <- as.formula(paste("v_y ~", rhs))
  fit <- tryCatch(
    AER::tobit(fml, left = if (is.null(lower)) -Inf else lower,
               right = if (is.null(upper)) Inf else upper, data = dat),
    error = function(e) e)
  if (inherits(fit, "error")) {
    msg <- conditionMessage(fit)
    if (grepl("initial iteration failed", msg, fixed = TRUE)) {
      refuse("non_estimable", "tobit optimization failed to start")
    }
    refuse("non_estimable", "tobit estimation failed")
  }
  cf <- coef(fit)  # slopes only (excludes Log(scale)); vcov has p+1 rows/cols
  if (any(is.na(cf)) || any(!is.finite(cf))) refuse("rank_deficient", "non-finite tobit coefficients")
  vc <- vcov(fit)
  if (any(is.na(vc)) || any(!is.finite(vc))) refuse("non_estimable", "non-finite tobit covariance")
  mu <- as.numeric(fit$linear.predictors)
  resid <- as.numeric(y - mu)
  p <- length(cf) + 1L  # full parameter count incl. Log(scale)
  if (nrow(vc) != p) engine_error()
  se_full <- sqrt(diag(vc))
  coef_names <- rownames(vc)
  # Map names to aliases: (Intercept) stays; v_x{j} -> regressor_{j};
  # Log(scale) stays (it is the scale parameter in logs, as in survreg/AER).
  # v_x is 3 chars, so the index starts at character 4.
  alias <- function(nm) {
    if (nm == "(Intercept)" || nm == "Log(scale)") nm
    else if (grepl("^v_x[0-9]+$", nm)) paste0("regressor_", as.integer(substr(nm, 4L, nchar(nm))))
    else nm
  }
  cnames <- vapply(coef_names, alias, character(1))
  # full parameter vector incl. Log(scale) = log(sigma); coef(fit) excludes it
  full_cf <- c(cf, log(fit$scale))
  if (length(full_cf) != p) engine_error()
  names(full_cf) <- cnames
  names(se_full) <- cnames
  coefs <- full_cf
  ses <- se_full
  sigma <- fit$scale
  loglik <- as.numeric(logLik(fit))
  Xd <- model.matrix(fml, data = dat)
  # design_names aliased (regressor_1...), never the fixed v_* names verbatim
  dn_alias <- vapply(colnames(Xd), function(nm) {
    if (nm == "(Intercept)") nm else alias(nm)
  }, character(1))
  emit(list(
    status = "ok",
    coefficients = as.list(coefs),
    standard_errors = as.list(ses),
    row_ids = payload$row_ids,
    residuals = as.list(as.numeric(resid)),
    design = lapply(seq_len(nrow(Xd)), function(i) as.list(as.numeric(Xd[i, ]))),
    design_names = as.list(dn_alias),
    covariance = lapply(seq_len(nrow(vc)), function(i) as.list(as.numeric(vc[i, ]))),
    metrics = list(loglik = loglik, sigma = as.numeric(sigma),
                   n_left_censored = as.integer(n_left),
                   n_right_censored = as.integer(n_right),
                   nobs = as.integer(length(y))),
    convergence = list(converged = TRUE, iterations = as.integer(fit$iter),
                       criterion = "survreg score tolerance"),
    warnings = list()
  ), "ok")
}

# ---- Structural VECM ------------------------------------------------------
run_svec <- function() {
  need_pkg("urca"); need_pkg("vars")
  mat <- as.matrix(payload$data)          # cols: s_1..s_m (levels, consecutive)
  check_finite_matrix(mat, "svec data")
  K <- payload$lag_order
  r <- payload$cointegration_rank
  m <- ncol(mat)
  n <- nrow(mat)
  if (r < 1L || r >= m) contract("invalid_rank", "rank must satisfy 1 <= r < m")
  if (K < 1L || n <= K + 1L) contract("insufficient_obs", "too few rows for lag order")
  # Bridge sends explicit 0/1 pattern matrices (1 = free/NA, 0 = restricted).
  to_pattern <- function(P) {
    # fromJSON(simplifyVector=TRUE) returns a proper matrix for a
    # list-of-rows pattern; use it as-is (unlist+byrow would transpose).
    M <- if (is.matrix(P)) P else matrix(as.numeric(unlist(P)), nrow = m, ncol = m, byrow = TRUE)
    if (any(dim(M) != c(m, m)) || any(!as.numeric(M) %in% c(0, 1))) contract("bad_restrictions", "pattern must be 0/1")
    M <- matrix(as.numeric(M), nrow = m, ncol = m)
    M[M == 1] <- NA_real_
    M
  }
  SR <- to_pattern(payload$sr_restrictions)
  LRm <- to_pattern(payload$lr_restrictions)
  det_term <- payload$deterministic
  if (!det_term %in% c("none", "const", "trend")) contract("bad_deterministic", "deterministic must be none/const/trend")
  colnames(mat) <- paste0("s_", seq_len(m))
  cj <- tryCatch(urca::ca.jo(mat, type = "trace", ecdet = det_term, K = K, spec = "longrun"),
                 error = function(e) e)
  if (inherits(cj, "error")) refuse("non_estimable", "ca.jo failed")
  set.seed(as.integer(payload$seed))
  sv <- tryCatch(vars::SVEC(cj, LR = LRm, SR = SR, r = r, lrtest = TRUE, boot = FALSE),
                 error = function(e) e)
  if (inherits(sv, "error")) {
    msg <- conditionMessage(sv)
    if (grepl("not identified", msg, fixed = TRUE) || grepl("unidentified", msg, fixed = TRUE)) {
      refuse("not_identified", "SVEC restrictions do not identify the model")
    }
    refuse("non_estimable", "SVEC estimation failed")
  }
  if (is.null(sv$SR) || any(!is.finite(sv$SR)) || any(!is.finite(sv$LR))) {
    refuse("non_estimable", "non-finite SVEC impact matrices")
  }
  vr <- tryCatch(urca::cajorls(cj, r = r), error = function(e) e)
  if (inherits(vr, "error")) refuse("non_estimable", "VECM residuals unavailable")
  resid <- as.matrix(residuals(vr$rlm))
  if (nrow(resid) != n - K) refuse("non_estimable", "residual row mismatch")
  if (any(!is.finite(resid))) refuse("non_estimable", "non-finite VECM residuals")
  lrtest <- sv$LRover
  metrics <- list(
    cointegration_rank = as.integer(r),
    lag_order = as.integer(K),
    deterministic = det_term,
    spec = "longrun",
    sigma_u = lapply(seq_len(m), function(i) as.list(as.numeric(sv$Sigma.U[i, ] / 100))),
    sr_impact = lapply(seq_len(m), function(i) as.list(as.numeric(sv$SR[i, ]))),
    lr_impact = lapply(seq_len(m), function(i) as.list(as.numeric(sv$LR[i, ]))),
    restrictions_sr = as.integer(sv$Restrictions[2L]),
    restrictions_lr = as.integer(sv$Restrictions[1L]),
    identification = if (!is.null(lrtest)) "over_identified" else "just_identified",
    iterations = as.integer(sv$iter)
  )
  if (!is.null(lrtest)) {
    metrics$lr_statistic <- as.numeric(lrtest$statistic)
    metrics$lr_df <- as.integer(lrtest$parameter)
    metrics$lr_pvalue <- as.numeric(pchisq(as.numeric(lrtest$statistic), as.numeric(lrtest$parameter), lower.tail = FALSE))
  }
  coefs <- list()
  for (i in seq_len(m)) for (j in seq_len(m)) {
    coefs[[paste0("sr_", i, j)]] <- sv$SR[i, j]
  }
  emit(list(status = "ok",
            coefficients = coefs,
            standard_errors = list(),
            row_ids = payload$row_ids,
            residuals = lapply(seq_len(nrow(resid)), function(i2) as.list(as.numeric(resid[i2, ]))),
            design = list(),
            design_names = list(),
            covariance = list(),
            metrics = metrics,
            convergence = list(converged = TRUE, iterations = as.integer(sv$iter),
                               criterion = "scoring conv.crit=1e-7"),
            warnings = list()), "ok")
}

# ---- Panel VAR (difference GMM) -------------------------------------------
run_panelvar <- function() {
  need_pkg("panelvar")
  sysdat <- payload$system            # rows: e_1..e_m, steps: t_1..t_N (per source row 1..N)
  m <- length(payload$system_names)
  X <- as.matrix(sysdat); check_finite_matrix(X, "panel data")
  # Build frame with fixed alias columns plus an observation tag (source position).
  dat <- data.frame(tag = seq_len(nrow(X)))
  for (j in seq_len(m)) dat[[paste0("s_", j)]] <- X[, j]
  dat$grp <- payload$entity_ids
  dat$tm <- as.numeric(payload$periods)
  dat <- dat[order(dat$grp, dat$tm), ]
  p <- as.integer(payload$lag_order)
  steps <- payload$steps
  if (!steps %in% c("onestep", "twostep")) contract("bad_steps", "steps must be onestep/twostep")
  if (isTRUE(payload$system_instruments)) contract("system_gmm_not_allowed", "difference GMM only")
  fit <- tryCatch(panelvar::pvargmm(
    dependent_vars = paste0("s_", seq_len(m)),
    lags = p,
    transformation = "fd",
    data = dat,
    panel_identifier = c("grp", "tm"),
    steps = steps,
    system_instruments = FALSE,
    max_instr_dependent_vars = 99L,
    min_instr_dependent_vars = 2L,
    collapse = isTRUE(payload$collapse),
    progressbar = FALSE), error = function(e) e)
  if (inherits(fit, "error")) refuse("non_estimable", "pvargmm failed")
  B <- if (steps == "twostep") fit$second_step else fit$first_step
  SE <- if (steps == "twostep") fit$standard_error_second_step else fit$standard_error_first_step
  if (is.null(B) || any(!is.finite(B))) refuse("non_estimable", "non-finite GMM coefficients")
  # Verified panelvar semantics (probed on 0.5.6):
  #  - Set_Vars$category follows first-appearance order of grp in the data as
  #    passed (we pass grp/tm-sorted data); Set_Vars$period keeps actual values.
  #  - fit$residuals[[g]] is a per-period residual matrix whose *finite* rows,
  #    in row order, are exactly the complete-FD rows of category g in
  #    ascending-period order. Verified by recomputation FD_y - B'FD_X.
  sv <- fit$Set_Vars
  fd_cols <- grep("^fd_", colnames(sv), value = TRUE)
  fd_dep <- paste0("fd_s_", seq_len(m))
  fd_lag <- grep("^fd_lag", colnames(sv), value = TRUE)
  need_cols <- intersect(c(fd_dep, fd_lag), colnames(sv))
  if (length(need_cols) == 0L) refuse("non_estimable", "panelvar FD columns unavailable")
  ok <- complete.cases(sv[, need_cols, drop = FALSE])
  sv_ok <- sv[ok, ]
  if (nrow(sv_ok) == 0L) refuse("non_estimable", "no usable FD rows")
  cat_order <- unique(dat$grp)
  key_dat <- paste0(match(dat$grp, cat_order), "::", dat$tm)
  pieces <- list()
  # panelvar 0.5.6: Set_Vars$category holds the original group labels and
  # fit$residuals[[k]] follows the *first-appearance order* of groups in
  # the data as passed (which is cat_order here). Index numerically.
  for (g in cat_order) {
    sub <- sv_ok[sv_ok$category == g, ]
    sub <- sub[order(sub$period), ]
    kk <- match(g, cat_order)
    rg <- as.matrix(fit$residuals[[kk]])
    finite_rows <- which(complete.cases(rg))
    if (length(finite_rows) != nrow(sub)) refuse("non_estimable", "panelvar residual count mismatch")
    tg <- dat$tag[match(paste0(kk, "::", sub$period), key_dat)]
    if (any(is.na(tg))) refuse("non_estimable", "panelvar row mapping failed")
    pieces[[length(pieces) + 1L]] <- list(tags = tg, resid = rg[finite_rows, , drop = FALSE])
  }
  o <- order(unlist(lapply(pieces, function(z) z$tags)))
  tags <- unlist(lapply(pieces, function(z) z$tags))[o]
  resid_all <- do.call(rbind, lapply(pieces, function(z) z$resid))[o, , drop = FALSE]
  if (any(!is.finite(resid_all))) refuse("non_estimable", "non-finite panel residuals")
  # coefficients aliased: lag{l}_endogenous_{eq}_to_endogenous_{src} etc.
  # B rows = equations (fd_s_*), cols = regressors (fd_lag{l}_s_*).
  coefs <- list(); ses <- list()
  rn <- rownames(B); cn <- colnames(B)
  alias_var <- function(nm) {
    # nm like fd_lag1_s_2 / fd_s_1 / fd_z... (we only pass s_* vars)
    sub("fd_", "", nm)
  }
  for (i2 in seq_len(nrow(B))) for (j2 in seq_len(ncol(B))) {
    eq <- alias_var(rn[i2]); src <- alias_var(cn[j2])
    # eq: s_{a}; src: lag{l}_s_{b}
    a <- as.integer(sub("^s_", "", eq))
    mm <- regmatches(src, regexec("^lag([0-9]+)_s_([0-9]+)$", src))[[1L]]
    if (length(mm) == 3L) {
      nm <- paste0("lag", mm[2L], "_endogenous_", a, "_to_endogenous_", mm[3L])
    } else {
      nm <- paste0("coef_", i2, "_", j2)
    }
    coefs[[nm]] <- B[i2, j2]
    if (!is.null(SE)) ses[[nm]] <- SE[i2, j2]
  }
  emit(list(status = "ok",
            coefficients = coefs,
            standard_errors = ses,
            row_ids = payload$row_ids[tags],
            residuals = lapply(seq_len(nrow(resid_all)), function(i2) as.list(as.numeric(resid_all[i2, ]))),
            design = list(), design_names = list(), covariance = list(),
            metrics = list(
              n_instruments = as.integer(dim(fit$weighting_matrix_first_step)[1L]),
              n_groups = as.integer(fit$nof_groups),
              nobs = as.integer(fit$nof_observations),
              transformation = "fd",
              system_gmm = FALSE,
              steps = steps),
            convergence = list(converged = TRUE, criterion = "GMM closed-form"),
            warnings = list()), "ok")
}

# ---- Dynamic CRE logit ----------------------------------------------------
run_cre <- function() {
  need_pkg("lme4")
  mat <- as.matrix(payload$data)   # cols: v_y, v_x1..v_xk (fitted rows only, t>=1)
  check_finite_matrix(mat, "cre data")
  y <- mat[, 1L]
  if (any(!y %in% c(0, 1))) contract("non_binary_outcome", "outcome must be coded 0/1")
  k <- ncol(mat) - 1L
  grp <- payload$entity_ids
  dat <- data.frame(y = as.integer(y),
                    ylag = as.integer(payload$ylag),
                    y0 = as.integer(payload$y0),
                    grp = factor(grp))
  xnames <- character(0)
  if (k > 0L) {
    xnames <- paste0("v_x", seq_len(k))
    for (j in seq_len(k)) dat[[xnames[j]]] <- mat[, j + 1L]
    mbnames <- paste0("v_xbar", seq_len(k))
    # entity means over the full window (computed Python-side, passed as xbar cols)
    xb <- as.matrix(payload$xbar)
    for (j in seq_len(k)) dat[[mbnames[j]]] <- xb[, j]
  } else {
    mbnames <- character(0)
  }
  rhs <- paste(c("ylag", xnames, mbnames, "y0"), collapse = " + ")
  fml <- as.formula(paste("y ~", rhs, "+ (1 | grp)"))
  fit <- tryCatch(lme4::glmer(fml, data = dat, family = binomial, nAGQ = 9L,
                              control = lme4::glmerControl(optimizer = "bobyqa",
                                                           optCtrl = list(maxfun = 100000L))),
                  error = function(e) e)
  if (inherits(fit, "error")) refuse("non_estimable", "glmer failed")
  msgs <- fit@optinfo$conv$lme4$messages
  if (!is.null(msgs) && length(msgs) > 0L) {
    m <- paste(msgs, collapse = " ")
    if (grepl("boundary", m, fixed = TRUE) || grepl("singular", m, fixed = TRUE) ||
        grepl("gradient", m, fixed = TRUE)) {
      refuse("boundary_fit", "random-effects variance at boundary or gradient failure")
    }
  }
  if (isTRUE(lme4::isSingular(fit))) refuse("boundary_fit", "singular fit (variance at boundary)")
  fe <- lme4::fixef(fit)
  vc <- as.matrix(vcov(fit))
  if (any(!is.finite(fe)) || any(!is.finite(vc))) refuse("non_estimable", "non-finite CRE estimates")
  if (any(diag(vc) > 1e8)) refuse("separation", "separation: non-finite identification")
  se <- sqrt(diag(vc))
  alias <- function(nm) {
    if (nm == "(Intercept)") return("(Intercept)")
    if (nm == "ylag") return("lagged_dependent")
    if (nm == "y0") return("initial_dependent")
    mm <- regmatches(nm, regexec("^v_xbar([0-9]+)$", nm))[[1L]]
    if (length(mm) == 2L) return(paste0("entity_mean_regressor_", mm[2L]))
    mm <- regmatches(nm, regexec("^v_x([0-9]+)$", nm))[[1L]]
    if (length(mm) == 2L) return(paste0("regressor_", mm[2L]))
    nm
  }
  cnames <- vapply(names(fe), alias, character(1))
  coefs <- fe; names(coefs) <- cnames
  ses <- se; names(ses) <- cnames
  resid <- as.numeric(residuals(fit, type = "response"))
  stdresid <- tryCatch(as.numeric(residuals(fit, type = "pearson")), error = function(e) NULL)
  if (!is.null(stdresid) && any(!is.finite(stdresid))) stdresid <- NULL
  Xd <- model.matrix(fit)
  emit(list(status = "ok",
            coefficients = as.list(coefs),
            standard_errors = as.list(ses),
            row_ids = payload$row_ids,
            residuals = as.list(resid),
            standardized_residuals = if (is.null(stdresid)) NULL else as.list(stdresid),
            design = lapply(seq_len(nrow(Xd)), function(i2) as.list(as.numeric(Xd[i2, ]))),
            design_names = colnames(Xd),
            covariance = lapply(seq_len(nrow(vc)), function(i2) as.list(as.numeric(vc[i2, ]))),
            metrics = list(
              loglik = as.numeric(logLik(fit)),
              random_intercept_variance = as.numeric(lme4::VarCorr(fit)$grp[1L]),
              random_intercept_sd = as.numeric(fit@theta[1L]),
              nobs = as.integer(nrow(dat)),
              n_groups = as.integer(length(unique(grp))),
              nAGQ = 9L),
            convergence = list(converged = TRUE, criterion = "bobyqa AGQ9"),
            warnings = list()), "ok")
}

main <- function() {
  switch(variant,
         tobit = run_tobit(),
         structural_vecm = run_svec(),
         panel_var = run_panelvar(),
         panel_logit_dynamic_cre = run_cre(),
         contract("unsupported_variant", "variant not in this adapter"))
}
tryCatch(main(), error = function(e) engine_error())
