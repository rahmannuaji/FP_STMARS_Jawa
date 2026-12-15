# Paper extras from R models (run from project root: Rscript scripts/05_paper_r_extras.R)
# 1) wall-clock refit time + complexity of the final MARS/SETAR models (configs re-read from NB 02-03 tuning CSVs)
# 2) ST-MARS sensitivity: spatial lag of anomalies S_queen_anom_lag1 = W (y_{t-1} - clim)
suppressPackageStartupMessages({library(earth); library(setartree)})
set.seed(42)
TAB <- "results/tables"
feat <- read.csv("data_fitur/dataset_st_features.csv")
tr <- feat$split == "train"; va <- feat$split == "val"; te <- feat$split == "test"
y <- feat$precip_mm_month; cl <- feat$clim_train
rmse <- function(a, b) sqrt(mean((a - b)^2))
TF <- list(raw = list(f = function(y, c) y, inv = function(z, c) z), sqrt = list(f = function(y, c) sqrt(y), inv = function(z, c) pmax(z, 0)^2),
           log1p = list(f = function(y, c) log1p(y), inv = function(z, c) expm1(z)), anom = list(f = function(y, c) y - c, inv = function(z, c) z + c))
# Feature sets identical to NB 02
T_ <- c("y_lag1", "y_lag2", "y_lag3", "y_lag12", "y_roll3_mean", "y_roll3_std", "sin_m", "cos_m", "clim_train")
M_ <- c("T2M_lag1", "RH2M_lag1", "PS_lag1", "WS10M_lag1", "u_wind_lag1", "v_wind_lag1")
C_ <- c(paste0("nino34_lag", 1:3), paste0("dmi_lag", 1:3))
STAT <- c("lat", "lon", "elevation_m")
SETS <- list(mars_t = T_, mars_tm = c(T_, M_), mars_tmc = c(T_, M_, C_), st_mars.queen = c(T_, M_, C_, "S_queen_lag1", "S_queen_lag2", STAT),
             st_mars.knn4 = c(T_, M_, C_, "S_knn4_lag1", STAT), st_mars.idw = c(T_, M_, C_, "S_idw_lag1", STAT))
NAMES <- c(mars_t = "MARS-T", mars_tm = "MARS-TM", mars_tmc = "MARS-TMC", st_mars = "ST-MARS")

tun <- read.csv(file.path(TAB, "tuning_st_mars.csv")); tun$stage <- sub("\\..*", "", tun$set)
best <- do.call(rbind, lapply(split(tun, tun$stage), function(d) d[which.min(d$val_rmse), ]))
fit_mars <- function(b, x = feat) earth(x[tr, SETS[[b$set]]], TF[[b$tf]]$f(y[tr], cl[tr]), degree = b$degree, nk = 101, minspan = b$span, endspan = b$span, nprune = b$nprune)

rt <- do.call(rbind, lapply(names(NAMES), function(s) {
  b <- best[s, ]; sec <- system.time(f <- fit_mars(b))[["elapsed"]]
  p <- pmax(TF[[b$tf]]$inv(as.vector(predict(f, feat[, SETS[[b$set]]])), cl), 0)
  # Refit must reproduce the NB 02 validation RMSE
  stopifnot(abs(rmse(p[va], y[va]) - b$val_rmse) < 1e-6)
  data.frame(slug = s, fit_seconds = sec, complexity = length(f$selected.terms), complexity_unit = "basis functions (incl. intercept)",
             n_candidate_terms = nrow(f$dirs), config = sprintf("degree=%d, target=%s, span=%d, nprune=%d", b$degree, b$tf, b$span, b$nprune))
}))

# SETAR configs from NB 03: tree = both/depth 2/raw, forest = 10 bagged trees, deepest, anom, median aggregation
V <- c(T_, M_, C_, "S_queen_lag1", "S_queen_lag2", STAT)
st <- read.csv(file.path(TAB, "tuning_setar.csv")); bt <- st[st$model == "SETAR-Tree", ][1, ]; bf <- st[st$model == "SETAR-Forest", ][which.min(st$val_rmse[st$model == "SETAR-Forest"]), ]
sec <- system.time(m <- setartree(feat[tr, V], label = TF[[bt$tf]]$f(y[tr], cl[tr]), stopping_criteria = bt$crit, depth = bt$depth, verbose = 0))[["elapsed"]]
rt <- rbind(rt, data.frame(slug = "setar_tree", fit_seconds = sec, complexity = m$num_leaves, complexity_unit = "leaves (OLS on 26 predictors each)", n_candidate_terms = NA,
                           config = sprintf("stop=%s, depth=%d, target=%s", bt$crit, bt$depth, bt$tf)))
set.seed(42)
sec <- system.time(fo <- setarforest(feat[tr, V], label = TF[[bf$tf]]$f(y[tr], cl[tr]), bagging_freq = 10, depth = bf$depth, num_cores = 1, verbose = 0))[["elapsed"]]
pf <- pmax(TF[[bf$tf]]$inv(apply(sapply(fo$trees, function(t) forecast(t, feat[, V])$predictions), 1, median), cl), 0)
stopifnot(abs(rmse(pf[va], y[va]) - bf$val_rmse) < 1e-6)
rt <- rbind(rt, data.frame(slug = "setar_forest", fit_seconds = sec, complexity = sum(sapply(fo$trees, `[[`, "num_leaves")), complexity_unit = "leaves over 10 trees",
                           n_candidate_terms = NA, config = sprintf("10 bagged trees, depth=%d, target=%s, median", bf$depth, bf$tf)))
write.csv(rt, file.path(TAB, "paper_runtime_r.csv"), row.names = FALSE)
print(rt)

# Spatial lag of anomalies: a_{j,t} = y_{j,t} - clim_train_{j,m}; S_anom_{i,t-1} = sum_j w_ij a_{j,t-1}
raw <- read.csv("data_mentah/rainfall_jawa_grid_2000_2025.csv")
W <- as.matrix(read.csv("data_fitur/W_queen.csv", row.names = 1))
clim <- ave(ifelse(raw$split == "train", raw$precip_mm_month, NA), raw$grid_id, raw$month, FUN = function(z) mean(z, na.rm = TRUE))
A <- tapply(raw$precip_mm_month - clim, list(raw$date, raw$grid_id), identity)[, rownames(W)]
S <- A %*% t(W)
S <- rbind(NA, S[-nrow(S), ]); rownames(S) <- rownames(A)
feat$S_queen_anom_lag1 <- S[cbind(feat$date, feat$grid_id)]
stopifnot(!anyNA(feat$S_queen_anom_lag1))

b <- best["st_mars", ]; base <- SETS[[b$set]]
main <- read.csv("results/predictions/pred_st_mars.csv")$y_pred
dm <- function(p0, p1) { d <- tapply((y[te] - p0[te])^2 - (y[te] - p1[te])^2, feat$date[te], mean); s <- mean(d) / sqrt(var(d) / length(d)); c(s, 2 * pt(-abs(s), length(d) - 1)) }
variant <- function(name, vars) {
  # Same ST-MARS config; nprune re-selected on val as in NB 02 sensitivity
  f <- earth(feat[tr, vars], TF[[b$tf]]$f(y[tr], cl[tr]), degree = b$degree, nk = 101, minspan = b$span, endspan = b$span, keepxy = TRUE)
  ks <- lapply(2:nrow(f$prune.terms), function(k) update(f, nprune = k))
  P <- sapply(ks, function(fk) pmax(TF[[b$tf]]$inv(as.vector(predict(fk, feat[, vars])), cl), 0))
  k <- which.min(apply(P[va, ], 2, rmse, y[va])); p <- P[, k]; fk <- ks[[k]]
  used <- colnames(fk$dirs)[colSums(abs(fk$dirs[fk$selected.terms, , drop = FALSE])) > 0]
  # Identical forecasts give 0/0 noise in DM, report NA instead
  d <- if (max(abs(main - p)) < 1e-6) c(NA, NA) else dm(main, p)
  data.frame(variant = name, nprune = length(fk$selected.terms), val_rmse = rmse(p[va], y[va]), test_rmse = rmse(p[te], y[te]),
             spatial_terms_selected = paste(grep("^S_", used, value = TRUE), collapse = " "), dm_stat_vs_main = d[1], dm_p_vs_main = d[2])
}
sl <- rbind(variant("main: S_queen_lag1, S_queen_lag2", base),
            variant("replace S_queen lags by S_queen_anom_lag1", c(setdiff(base, c("S_queen_lag1", "S_queen_lag2")), "S_queen_anom_lag1")),
            variant("add S_queen_anom_lag1", c(base, "S_queen_anom_lag1")))
sl$cor_with_anom_target_train <- c(cor(feat$S_queen_lag1[tr], (y - cl)[tr]), rep(cor(feat$S_queen_anom_lag1[tr], (y - cl)[tr]), 2))
write.csv(sl, file.path(TAB, "sensitivity_spatial_lag_anom.csv"), row.names = FALSE)
print(sl)
