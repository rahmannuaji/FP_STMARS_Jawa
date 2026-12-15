"""IEEE Access figures (English, 600 DPI PNG + vector PDF) and paper tables (English CSV + Markdown preview).

Run from project root after NB 00-07 and scripts/05_paper_r_extras.R:
    .venv\\Scripts\\python.exe scripts/06_paper_figures_tables.py
Reads only results/, data_fitur/, data_mentah/, data_peta/; writes results/paper/{figures,tables}/.
"""
import json, time, warnings
import matplotlib.dates
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.colors import TwoSlopeNorm
from pathlib import Path
from scipy import stats
from scipy.special import xlogy

warnings.filterwarnings("ignore", category=FutureWarning)
SEED, ALPHA = 42, 0.10
ROOT = Path(__file__).resolve().parents[1]
PRD, TAB = ROOT / "results/predictions", ROOT / "results/tables"
OUTF, OUTT = ROOT / "results/paper/figures", ROOT / "results/paper/tables"
for p in (OUTF, OUTT): p.mkdir(parents=True, exist_ok=True)

# IEEE style: Times New Roman 8 pt, single column 3.5 in, double column 7.16 in
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix", "font.size": 8,
                     "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": .5, "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": .02})
COL, DBL = 3.5, 7.16
# Validated categorical slots 1-3 (dataviz reference palette) + ink colors
BLUE, ORANGE, AQUA, INK, GREY = "#257de0", "#f47230", "#00b894", "#191919", "#8a8a8a"

def save(fig, name):
    fig.savefig(OUTF / f"{name}.png", dpi=600); fig.savefig(OUTF / f"{name}.pdf"); plt.close(fig)

def panel(ax, k, y=-0.30):
    # IEEE sub-figure label centered under the panel
    ax.text(.5, y, f"({k})", transform=ax.transAxes, ha="center", va="top", fontsize=8)

TABLES = {}
def table(name, df, title, digits=3):
    df = df.round(digits)
    df.to_csv(OUTT / f"{name}.csv", index=False)
    TABLES[name] = (title, df)

# ---------------------------------------------------------------- data
raw = pd.read_csv(ROOT / "data_mentah/rainfall_jawa_grid_2000_2025.csv", parse_dates=["date"])
feat = pd.read_csv(ROOT / "data_fitur/dataset_st_features.csv", parse_dates=["date"])
ID = ["grid_id", "grid_row", "grid_col", "wilayah", "subregion", "date", "year", "month", "split", "precip_mm_month"]
PRED = [c for c in feat.columns if c not in ID]
grids = raw.drop_duplicates("grid_id").set_index("grid_id")[["lat", "lon", "elevation_m", "wilayah", "subregion"]]
MODELS = {"climatology": "Climatology", "snaive": "Seasonal Naive", "st_ridge": "ST-Ridge", "mars_t": "MARS-T", "mars_tm": "MARS-TM",
          "mars_tmc": "MARS-TMC", "st_mars": "ST-MARS", "setar_tree": "SETAR-Tree", "setar_forest": "SETAR-Forest",
          "lightgbm": "LightGBM", "hybrid_st_mars_lgbm": "Hybrid ST-MARS+LGBM", "st_kan": "ST-KAN"}
P = {m: pd.read_csv(PRD / f"pred_{m}.csv", parse_dates=["date"]) for m in MODELS}
INT = pd.read_csv(PRD / "intervals_conformal_test.csv", parse_dates=["date"])
NAME2SLUG = {P[m].model_name.iat[0]: m for m in MODELS}
INT["slug"] = INT.model_name.map(NAME2SLUG)
final = pd.read_csv(TAB / "metrics_all_final.csv")
nino = raw.drop_duplicates("date").set_index("date").nino34
ELNINO = nino[(nino.index.year >= 2023) & (nino >= 0.5)].index
JBS = ["J09", "J13", "J16"]
SUB_EN = {"Banten & Jabar": "Banten & West Java", "Jateng & DIY": "Central Java & Yogyakarta", "Jatim & Madura": "East Java & Madura"}
land = json.load(open(ROOT / "data_peta/ne_10m_land.geojson", encoding="utf-8"))
BOX = (105.1, 114.9, -8.95, -5.6)

def coast(ax, box=BOX):
    for f in land["features"]:
        polys = f["geometry"]["coordinates"] if f["geometry"]["type"] == "MultiPolygon" else [f["geometry"]["coordinates"]]
        for poly in polys:
            x, y = np.array(poly[0]).T
            if x.max() > box[0] and x.min() < box[1] and y.max() > box[2] and y.min() < box[3]: ax.plot(x, y, c=INK, lw=.45)
    ax.set(xlim=box[:2], ylim=box[2:], aspect="equal"); ax.grid(False)
    ax.set_xticks(range(106, 115, 2)); ax.set_xticklabels([f"{v}°E" for v in range(106, 115, 2)])
    ax.set_yticks([-8, -7, -6]); ax.set_yticklabels(["8°S", "7°S", "6°S"])

def cells(ax, values, cmap, norm=None, label=None, fmt=None):
    # One 0.625° x 0.5° rectangle per MERRA-2 cell, filled by value
    cm, nm = plt.get_cmap(cmap), norm or plt.Normalize(values.min(), values.max())
    for g, v in values.items():
        la, lo = grids.loc[g, ["lat", "lon"]]
        ax.add_patch(Rectangle((lo - .3125, la - .25), .625, .5, fc=cm(nm(v)), ec="white", lw=.6, zorder=2))
        if fmt: ax.text(lo, la, fmt(g, v), ha="center", va="center", fontsize=5, zorder=4, color="white" if nm(v) > .6 else INK)
    coast(ax)
    sm = plt.cm.ScalarMappable(norm=nm, cmap=cm)
    return sm

# ============================================================ FIGURES
# Fig. 1 methodology flowchart (vector)
fig, ax = plt.subplots(figsize=(DBL, 3.1)); ax.set(xlim=(0, 100), ylim=(0, 46)); ax.axis("off")
STAGES = [("Data\n312 months × 44 cells","#eef4fc", ["MERRA-2 / NASA POWER\n44 cells, 2000–2025", "Niño 3.4 (ERSSTv5)\nDMI (HadISST1.1)", "CHIRPS v2.0\n(homogeneity audit)"]),
          ("Features\nlagged, $\\leq t-1$ only","#eefaf6", ["Temporal lags $y_{t-k}$,\nrolling mean/SD", "Spatial lags $\\mathbf{W}y_{t-k}$\nQueen / kNN4 / IDW", "Local met., climate\nindices, harmonics"]),
          ("Models\nfit 2001–19, tuned 2020–22","#fdf1ea", ["Baselines: Climatology,\nSeasonal Naive, ST-Ridge", "ST-MARS (span 528)\n+ Hybrid residual LGBM", "SETAR-Tree/Forest,\nLightGBM+SHAP, ST-KAN"]),
          ("Uncertainty\n90% intervals","#f4f1fd", ["Split conformal", "ACP ($\\gamma = 0.01$)", "Grid-normalized\nACP-n ($\\hat{\\sigma}_i$ = SD$_{train}$)"]),
          ("Evaluation\ntest 2023–2025","#f5f5f5", ["RMSE, MAE, SS, F1$_{dry/wet}$,\nresidual Moran's I", "DM-HLN + BH; Kupiec,\nChristoffersen", "PICP, MPIW, Winkler;\nTreeSHAP / knots / B-splines"])]
w, gap = 17.4, 2.8
for k, (head, fc, items) in enumerate(STAGES):
    x = k * (w + gap) + .3
    ax.add_patch(FancyBboxPatch((x, 1), w, 44, boxstyle="round,pad=0,rounding_size=1.6", fc=fc, ec="#c9c9c9", lw=.6))
    ax.text(x + w / 2, 43.2, head.split("\n")[0], ha="center", va="top", fontsize=7.5, weight="bold")
    if "\n" in head: ax.text(x + w / 2, 39.4, head.split("\n")[1], ha="center", va="top", fontsize=6, color="#555555")
    for j, it in enumerate(items):
        y = 30 - j * 10.7
        ax.add_patch(FancyBboxPatch((x + 1, y - 4.3), w - 2, 8.6, boxstyle="round,pad=0,rounding_size=1.1", fc="white", ec="#d5d5d5", lw=.5))
        ax.text(x + w / 2, y, it, ha="center", va="center", fontsize=5.7, linespacing=1.15)
    if k < len(STAGES) - 1:
        ax.annotate("", xy=(x + w + gap - .2, 19.3), xytext=(x + w + .2, 19.3), arrowprops=dict(arrowstyle="-|>", color=INK, lw=.8))
save(fig, "fig01_methodology_flowchart")

# Fig. 2 study area: 44 cells, mean monthly rainfall (train), cell IDs
mean_tr = raw[raw.split == "train"].groupby("grid_id").precip_mm_month.mean()
fig, ax = plt.subplots(figsize=(DBL, 2.4))
sm = cells(ax, mean_tr, "Blues", label=None, fmt=lambda g, v: g)
for g in JBS + ["J06"]:
    la, lo = grids.loc[g, ["lat", "lon"]]
    ax.add_patch(Rectangle((lo - .3125, la - .25), .625, .5, fc="none", ec=ORANGE if g in JBS else INK, lw=1.3, zorder=3))
fig.colorbar(sm, ax=ax, fraction=.025, pad=.01, label="Mean rainfall 2000–2019 (mm/month)")
ax.set(xlabel="Longitude", ylabel="Latitude")
ax.plot([], [], "s", mfc="none", mec=ORANGE, mew=1.3, label="J09, J13, J16 (post-2015 shift)")
ax.plot([], [], "s", mfc="none", mec=INK, mew=1.3, label="J06 (Jakarta, Fig. 4)")
ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="none", framealpha=1)
save(fig, "fig02_study_area_grid")

# Fig. 3 Moran's I and MERRA-2 homogeneity audit
W = {k: pd.read_csv(ROOT / f"data_fitur/W_{k}.csv", index_col=0) for k in ["queen", "knn4", "idw"]}
Y = raw.pivot(index="date", columns="grid_id", values="precip_mm_month")[W["queen"].index]
def moran(x, w):
    z = x - x.mean()
    return len(x) / w.sum() * z @ w @ z / (z @ z)
mi = pd.DataFrame({k: [moran(y, w.values) for y in Y.values] for k, w in W.items()}, index=Y.index)
mtab = pd.read_csv(TAB / "morans_i_nb00.csv").set_index("W")
assert np.allclose(mi.mean().values, mtab.loc[mi.columns, "I_rata2_bulanan"].values), "Moran's I differs from NB 00"
ch = pd.read_csv(ROOT / "data_mentah/chirps_jawa_grid_2000_2025.csv", parse_dates=["date"])
d = raw.merge(ch, on=["grid_id", "date"])
yr = d.groupby(["year", "grid_id"])[["precip_mm_month", "chirps_mm_month"]].mean().unstack()
ratio = pd.DataFrame({k: yr[c][JBS].mean(axis=1) / yr[c].drop(columns=JBS).mean(axis=1) for k, c in [("MERRA-2", "precip_mm_month"), ("CHIRPS v2.0", "chirps_mm_month")]})
isl = d.groupby("year")[["precip_mm_month", "chirps_mm_month"]].mean().set_axis(["MERRA-2", "CHIRPS v2.0"], axis=1)
fig = plt.figure(figsize=(DBL, 3.9)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=.75, wspace=.25)
ax = fig.add_subplot(gs[0, :])
for (k, lab), c, ls in zip([("queen", "Queen"), ("knn4", "kNN-4"), ("idw", "IDW")], [BLUE, ORANGE, AQUA], ["-", "--", ":"]):
    ax.plot(mi.index, mi[k].rolling(12).mean(), c=c, ls=ls, lw=1.1, label=f"$\\mathbf{{W}}_{{\\mathrm{{{lab}}}}}$")
for t, s in [("2020-01-01", "val"), ("2023-01-01", "test")]:
    ax.axvline(pd.Timestamp(t), c=GREY, ls="--", lw=.7); ax.text(pd.Timestamp(t), ax.get_ylim()[1], f" {s}", va="top", fontsize=7, color=GREY)
ax.set(ylabel="Moran's I (12-month mean)"); ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.0)); panel(ax, "a", -.22)
for j, (df, yl) in enumerate([(ratio, "Rainfall ratio J09/J13/J16\nto other 41 cells"), (isl, "Java mean rainfall\n(mm/month)")]):
    ax = fig.add_subplot(gs[1, j])
    for (k, c, mk) in [("MERRA-2", BLUE, "o"), ("CHIRPS v2.0", ORANGE, "s")]: ax.plot(df.index, df[k], c=c, marker=mk, ms=2.5, lw=1, label=k)
    ax.axvline(2014.5, c=GREY, ls="--", lw=.7); ax.set(xlabel="Year", ylabel=yl); ax.legend(loc="upper left"); panel(ax, "bc"[j], -.38)
save(fig, "fig03_morans_i_homogeneity_audit")

# Fig. 4 out-of-sample series + 90% ACP-n band, low-error vs high-error cell
iv = INT[(INT.method == "acp_norm") & INT.slug.isin(["st_mars", "hybrid_st_mars_lgbm"])]
fig, axes = plt.subplots(2, 1, figsize=(DBL, 3.9), sharex=True)
for ax, g, k in zip(axes, ["J06", "J13"], "ab"):
    s, h = iv[(iv.grid_id == g) & (iv.slug == "st_mars")].sort_values("date"), iv[(iv.grid_id == g) & (iv.slug == "hybrid_st_mars_lgbm")].sort_values("date")
    # El Niño marked as a strip on top so it does not tint the interval band
    ax.axvspan(ELNINO.min() - pd.Timedelta(days=15), ELNINO.max() + pd.Timedelta(days=15), ymin=.96, ymax=1, color=ORANGE, alpha=.55, lw=0, label="El Niño months (top strip)")
    ax.fill_between(s.date, s.lo, s.hi, color=BLUE, alpha=.18, lw=0, label="90% ACP-n interval (ST-MARS)")
    ax.plot(s.date, s.y_true, c=INK, marker="o", ms=2.6, lw=1, label="Observed (MERRA-2)")
    ax.plot(s.date, s.y_pred, c=BLUE, lw=1.2, label="ST-MARS")
    ax.plot(h.date, h.y_pred, c=ORANGE, lw=1.1, ls="--", label="Hybrid ST-MARS+LGBM")
    ax.axvline(pd.Timestamp("2025-05-01"), c=GREY, ls=":", lw=.8)
    r = lambda t: np.sqrt((t.y_true - t.y_pred).pow(2).mean())
    cov = ((s.y_true >= s.lo) & (s.y_true <= s.hi)).mean()
    ax.set_title(f"{g} ({grids.loc[g, 'wilayah']}): RMSE ST-MARS = {r(s):.1f} mm, Hybrid = {r(h):.1f} mm, ACP-n PICP = {cov:.2f}", loc="left")
    ax.set(ylabel="Rainfall (mm/month)", ylim=(0, None)); panel(ax, k, -.12 if k == "a" else -.32)
axes[0].text(pd.Timestamp("2025-05-01"), axes[0].get_ylim()[1] * .97, " May 2025", fontsize=7, color=GREY, va="top")
axes[1].set_xlabel("Month (test period)"); axes[1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
axes[0].legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, 1.13))
fig.subplots_adjust(hspace=.45)
save(fig, "fig04_test_series_acpn_bands")

# Fig. 5 monthly coverage of ST-MARS intervals
st_iv = INT[INT.slug == "st_mars"].assign(hit=lambda t: (t.y_true >= t.lo) & (t.y_true <= t.hi))
cov_m = st_iv.groupby(["date", "method"]).hit.mean().unstack()
fig, ax = plt.subplots(figsize=(DBL, 2.2))
ax.axvspan(ELNINO.min() - pd.Timedelta(days=15), ELNINO.max() + pd.Timedelta(days=15), color="#fbe3d6", lw=0, label="El Niño months")
for k, lab, c, ls, mk in [("split", "Split CP", GREY, ":", "^"), ("acp", "ACP", ORANGE, "--", "s"), ("acp_norm", "ACP-n", BLUE, "-", "o")]:
    ax.plot(cov_m.index, cov_m[k], c=c, ls=ls, marker=mk, ms=2.6, lw=1, label=f"{lab} (overall {st_iv[st_iv.method == k].hit.mean():.3f})")
ax.axhline(1 - ALPHA, c=INK, lw=.7, label="Nominal 0.90")
for t in ["2023-12-01", "2025-05-01"]:
    v = cov_m.loc[t, "acp_norm"]; ax.annotate(pd.Timestamp(t).strftime("%b %Y"), (pd.Timestamp(t), v), xytext=(6, -2), textcoords="offset points", fontsize=7)
ax.set(ylabel="Monthly PICP (44 cells)", xlabel="Month (test period)", ylim=(.3, 1.02)); ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(.5, 1.0))
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
save(fig, "fig05_monthly_coverage_st_mars")

# Fig. 6 spatial maps: RMSE, PICP ACP, PICP ACP-n, delta RMSE Hybrid - ST-MARS
cg = pd.read_csv(TAB / "coverage_per_grid_st_mars.csv").set_index("grid_id")
te_rmse = lambda m: P[m][P[m].split == "test"].groupby("grid_id").residual.apply(lambda r: np.sqrt((r ** 2).mean()))
drmse = te_rmse("hybrid_st_mars_lgbm") - te_rmse("st_mars")
fig, axes = plt.subplots(4, 1, figsize=(DBL, 7.6))
specs = [(cg.rmse, "Blues", None, "Test RMSE ST-MARS\n(mm/month)", lambda g, v: f"{v:.0f}"),
         (cg.picp_acp, "RdBu", TwoSlopeNorm(.9, .7, 1.0), "PICP, global ACP", lambda g, v: f"{v:.2f}"),
         (cg.picp_acp_norm, "RdBu", TwoSlopeNorm(.9, .7, 1.0), "PICP, ACP-n", lambda g, v: f"{v:.2f}"),
         (drmse, "RdBu_r", TwoSlopeNorm(0, -abs(drmse).max(), abs(drmse).max()), "ΔRMSE Hybrid − ST-MARS\n(mm/month)", lambda g, v: f"{v:+.1f}")]
for ax, (v, cm, nm, lab, fmt), k in zip(axes, specs, "abcd"):
    sm = cells(ax, v, cm, nm, fmt=fmt); fig.colorbar(sm, ax=ax, fraction=.025, pad=.01, label=lab); panel(ax, k, -.2)
fig.subplots_adjust(hspace=.45)
save(fig, "fig06_spatial_rmse_coverage_delta")

# Fig. 7 three-paradigm Niño 3.4 response + MSE decomposition
import lightgbm as lgb, shap, torch, torch.nn as nn, torch.nn.functional as F
tr, va, te = (feat.split == s for s in ("train", "val", "test"))
y = feat.precip_mm_month
rmse = lambda a, b: float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
RUNTIME = {}
# LightGBM refit with the NB 04 best config; must reproduce pred_lightgbm.csv
b = pd.read_csv(TAB / "tuning_lightgbm.csv").iloc[0]
assert b.tf == "raw"
LBASE = dict(n_estimators=3000, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, deterministic=True, force_row_wise=True, verbose=-1)
t0 = time.time()
lgbm = lgb.LGBMRegressor(num_leaves=int(b.num_leaves), learning_rate=b.learning_rate, min_child_samples=int(b.min_child_samples), **LBASE).fit(
    feat.loc[tr, PRED], y[tr], eval_X=(feat.loc[va, PRED],), eval_y=(y[va],), callbacks=[lgb.early_stopping(100, verbose=False)])
RUNTIME["lightgbm"] = (time.time() - t0, int(lgbm.best_iteration_) * int(b.num_leaves), "leaves (trees x leaves)", f"{lgbm.best_iteration_} trees, {int(b.num_leaves)} leaves, lr={b.learning_rate}")
assert np.allclose(np.clip(lgbm.predict(feat[PRED]), 0, None), P["lightgbm"].y_pred, atol=1e-6)
sv = shap.TreeExplainer(lgbm).shap_values(feat.loc[te, PRED])

# ST-KAN: rebuild NB 06 architecture and load saved weights; must reproduce pred_st_kan.csv
class KANLayer(nn.Module):
    def __init__(self, nin, nout, G=8, k=3, lo=-3.0, hi=3.0):
        super().__init__(); h = (hi - lo) / G; self.k = k
        self.register_buffer("t", torch.linspace(lo - k * h, hi + k * h, G + 2 * k + 1))
        self.coef = nn.Parameter(torch.zeros(nin, nout, G + k)); self.wb = nn.Parameter(torch.zeros(nin, nout))
    def basis(self, x):
        t, x = self.t, x.unsqueeze(-1); B = ((x >= t[:-1]) & (x < t[1:])).float()
        for p in range(1, self.k + 1):
            B = (x - t[:-(p + 1)]) / (t[p:-1] - t[:-(p + 1)]) * B[..., :-1] + (t[p + 1:] - x) / (t[p + 1:] - t[1:-p]) * B[..., 1:]
        return B
    def forward(self, x):
        return (torch.einsum("nig,iog->nio", self.basis(x), self.coef) + F.silu(x).unsqueeze(-1) * self.wb).sum(1)
kb = pd.read_csv(TAB / "tuning_st_kan.csv").iloc[0]
assert kb.tf == "raw"
net = nn.Sequential(KANLayer(len(PRED), int(kb.hidden)), KANLayer(int(kb.hidden), 1))
net.load_state_dict(torch.load(TAB / "st_kan_state.pt")); net.eval()
mu, sd = feat.loc[tr, PRED].mean(), feat.loc[tr, PRED].std()
# NB 06 scales the target with numpy std (ddof=0)
zm, zs = y[tr].mean(), y[tr].std(ddof=0)
kan = lambda X: net(torch.tensor(((X - mu) / sd).values, dtype=torch.float32)).squeeze(1).detach().numpy() * zs + zm
assert np.allclose(np.clip(kan(feat[PRED]), 0, None), P["st_kan"].y_pred, atol=1e-3)
RUNTIME["st_kan"] = (float(kb.detik), sum(p.numel() for p in net.parameters()), "trainable parameters", f"[28, {int(kb.hidden)}, 1], G=8, k=3, lr={kb.lr}")

knots = pd.read_csv(TAB / "knots_st_mars.csv")
xt = feat.loc[te, "nino34_lag1"].values
xs = np.linspace(xt.min(), xt.max(), 200)
def mars_curve(x):
    k = knots[knots["var"] == "nino34_lag1"]
    return sum(r.coef * np.maximum(0, r.dir * (x - r.knot)) for r in k.itertuples())
def kan_curve(x):
    X = pd.DataFrame(np.repeat(mu.values[None], len(x), 0), columns=PRED); X["nino34_lag1"] = x
    return kan(X)
KNOT = float(knots.loc[knots["var"] == "nino34_lag1", "knot"].iat[0])

# MSE decomposition on test: e_it = mean_i(e_t) + local; MSE = island-wide + local share
def mse_decomp(m):
    t = P[m][P[m].split == "test"]
    eb = t.groupby("date").residual.transform("mean")
    return pd.Series({"mse": (t.residual ** 2).mean(), "island": (eb ** 2).mean(), "local": ((t.residual - eb) ** 2).mean()})
dec = pd.DataFrame({MODELS[m].replace(" ST-MARS+LGBM", ""): mse_decomp(m) for m in ["st_ridge", "st_mars", "setar_forest", "lightgbm", "hybrid_st_mars_lgbm", "st_kan"]}).T
assert np.allclose(dec.island + dec.local, dec.mse)

fig, axes = plt.subplots(1, 4, figsize=(DBL, 2.2), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.2], wspace=.5))
curves = [("ST-MARS hinge terms", xs, mars_curve(xs) - mars_curve(xt).mean(), BLUE),
          (None, None, None, None), ("ST-KAN partial B-spline effect", xs, kan_curve(xs) - kan_curve(xt).mean(), AQUA)]
for j, ax in enumerate(axes[:3]):
    if j == 1:
        sh = sv[:, PRED.index("nino34_lag1")]
        ax.scatter(xt, sh, s=2, c=ORANGE, alpha=.25, lw=0)
        bins = pd.Series(sh).groupby(pd.qcut(xt, 12, duplicates="drop"), observed=True)
        ax.plot(pd.Series(xt).groupby(pd.qcut(xt, 12, duplicates="drop"), observed=True).mean(), bins.mean(), c=INK, lw=1.1)
        ax.set_title("LightGBM TreeSHAP", fontsize=7.5)
    else:
        title, x, c, col = curves[j]; ax.plot(x, c, c=col, lw=1.4); ax.set_title(title, fontsize=7.5)
    ax.axvline(KNOT, c=GREY, ls="--", lw=.8); ax.axhline(0, c=GREY, lw=.5)
    ax.set(xlabel="Niño 3.4 at $t-1$ (°C)"); panel(ax, "abc"[j], -.3)
axes[0].set_ylabel("Centered effect (mm/month)")
axes[0].text(KNOT, axes[0].get_ylim()[1], f" knot {KNOT:.2f} °C".replace("-", "−"), fontsize=6.5, va="top", color=GREY)
ax = axes[3]; yy = np.arange(len(dec))
ax.barh(yy, dec.island, color=BLUE, height=.62, label="Island-wide (synchronous)")
ax.barh(yy, dec.local, left=dec.island, color="#a9cdf3", height=.62, label="Local (cell-specific)")
for i, r in enumerate(dec.itertuples()): ax.text(r.island / 2, i, f"{r.island / r.mse:.0%}", ha="center", va="center", fontsize=6, color="white")
ax.set_yticks(yy); ax.set_yticklabels(dec.index, fontsize=6.5); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
ax.set(xlabel="Test MSE (mm²/month²)"); ax.legend(loc="lower center", bbox_to_anchor=(.4, 1.0), fontsize=6.2); panel(ax, "d", -.3)
save(fig, "fig07_nino34_consensus_mse_decomposition")

# ============================================================ TABLES (existing results, English)
# Descriptive statistics by split (target + key predictors)
DESC = {"precip_mm_month": "Rainfall (mm/month)", "y_lag1": "Rainfall lag 1 (mm)", "S_queen_lag1": "Spatial lag Queen (mm)", "T2M_lag1": "T2M lag 1 (°C)",
        "RH2M_lag1": "RH2M lag 1 (%)", "PS_lag1": "PS lag 1 (kPa)", "WS10M_lag1": "WS10M lag 1 (m/s)", "nino34_lag1": "Niño 3.4 lag 1 (°C)",
        "dmi_lag1": "DMI lag 1 (°C)", "elevation_m": "Elevation (m)"}
rows = []
for v, lab in DESC.items():
    for s in ["train", "val", "test"]:
        x = feat.loc[feat.split == s, v]
        rows.append(dict(variable=lab, split=s, n=len(x), mean=x.mean(), sd=x.std(), min=x.min(), q1=x.quantile(.25), median=x.median(),
                         q3=x.quantile(.75), max=x.max(), skewness=stats.skew(x), excess_kurtosis=stats.kurtosis(x)))
table("tab01_descriptive_statistics", pd.DataFrame(rows), "Descriptive statistics of the target and key predictors by chronological split", 2)

# Multicollinearity: VIF of all 28 predictors on train + key correlations
# y_roll3_mean = mean(y_lag1..3) exactly, so it is left out of the inverse and reported as VIF = inf
assert np.allclose(feat.y_roll3_mean, feat[["y_lag1", "y_lag2", "y_lag3"]].mean(axis=1))
PV = [p for p in PRED if p != "y_roll3_mean"]
vif = pd.DataFrame({"predictor": PV + ["y_roll3_mean"], "vif": list(np.diag(np.linalg.inv(feat.loc[tr, PV].corr().values))) + [np.inf]}).sort_values("vif", ascending=False)
pairs = [("y_lag1", "S_queen_lag1"), ("y_lag1", "S_knn4_lag1"), ("S_queen_lag1", "S_knn4_lag1"), ("S_queen_lag1", "S_idw_lag1"), ("nino34_lag1", "nino34_lag2"),
         ("nino34_lag1", "nino34_lag3"), ("elevation_m", "PS_lag1"), ("elevation_m", "T2M_lag1"), ("y_lag1", "y_roll3_mean"), ("clim_train", "y_lag12")]
cr = feat.loc[tr, PRED].corr()
vif["max_abs_corr_with"] = [cr[p].drop(p).abs().idxmax() for p in vif.predictor]
vif["max_abs_corr"] = [cr[p].drop(p).abs().max() for p in vif.predictor]
table("tab02_vif_multicollinearity", vif, "Variance inflation factors of the 28 shared predictors (train 2001–2019); y_roll3_mean is an exact linear combination of y_lag1–3", 3)
table("tab02b_key_correlations", pd.DataFrame([dict(variable_1=a, variable_2=b, pearson_r=cr.loc[a, b]) for a, b in pairs]), "Pearson correlations of key collinear predictor pairs (train)", 3)

# Moran's I
mt = mtab.reset_index()
mt["W"] = mt.W.map({"queen": "Queen", "knn4": "kNN-4", "idw": "IDW"})
table("tab03_morans_i", mt.set_axis(["W", "mean_monthly_I", "mean_August_I", "I_26yr_climatology", "p_26yr", "I_August_climatology", "p_August", "share_months_I_positive"], axis=1),
      "Global Moran's I of monthly rainfall (permutation test, R = 9999)", 4)

# Linearity tests: rejections at 5% before/after BH
lin = pd.read_csv(TAB / "linearity_tests_grid.csv")
lr = []
for test_, col in [("Teräsvirta LM", "terasvirta_p"), ("BDS m=2", "bds_p_m2"), ("BDS m=3", "bds_p_m3")]:
    for ser, suf in [("anomaly", ""), ("season-standardized anomaly", "_z")]:
        lr.append(dict(test=test_, series=ser, reject_raw_p=int((lin[col + suf] < .05).sum()), reject_bh=int((lin[col + suf + "_bh"] < .05).sum()), n_cells=len(lin),
                       median_p=lin[col + suf].median()))
table("tab04_linearity_tests", pd.DataFrame(lr), "Cells (of 44) rejecting linearity / i.i.d. at 5% on train anomalies, raw and BH-adjusted", 3)

# Homogeneity audit
aud = pd.read_csv(TAB / "audit_2015_merra2_chirps.csv")
top = aud.sort_values("merra2_rasio_era", ascending=False).head(6)
isl_row = pd.DataFrame([dict(grid_id="Java mean (44)", merra2_2000_2014=d[d.year < 2015].precip_mm_month.mean(), merra2_2015_2025=d[d.year >= 2015].precip_mm_month.mean(),
                             chirps_2000_2014=d[d.year < 2015].chirps_mm_month.mean(), chirps_2015_2025=d[d.year >= 2015].chirps_mm_month.mean(),
                             rh2m_selisih=aud.rh2m_selisih.mean(), r_bulanan_merra2_chirps=aud.r_bulanan_merra2_chirps.mean())])
isl_row["merra2_rasio_era"] = isl_row.merra2_2015_2025 / isl_row.merra2_2000_2014; isl_row["chirps_rasio_era"] = isl_row.chirps_2015_2025 / isl_row.chirps_2000_2014
ha = pd.concat([top, isl_row])
ha.insert(1, "location", ha.grid_id.map(grids.wilayah).fillna(""))
table("tab05_homogeneity_audit", ha.set_axis(["cell", "location", "MERRA2_2000_2014", "MERRA2_2015_2025", "CHIRPS_2000_2014", "CHIRPS_2015_2025",
                                              "RH2M_change_pct", "monthly_r_MERRA2_CHIRPS", "MERRA2_era_ratio", "CHIRPS_era_ratio"], axis=1),
      "MERRA-2 vs. CHIRPS v2.0 era means (mm/month), six cells with largest MERRA-2 ratio and Java mean", 2)

# Ablation (main + anomaly-locked control)
abl = pd.read_csv(TAB / "ablation_anom_control.csv")
tun = pd.read_csv(TAB / "tuning_st_mars.csv"); tun["stage"] = tun.set.str.split(".").str[0]
bm = tun.loc[tun.groupby("stage").val_rmse.idxmin()].set_index("stage")
slug = {"MARS-T": "mars_t", "MARS-TM": "mars_tm", "MARS-TMC": "mars_tmc", "ST-MARS": "st_mars"}
ab = pd.DataFrame({"model": abl.model_name, "added_block": ["temporal + seasonal", "+ local meteorology", "+ climate indices", "+ spatial lag (Queen) + static"],
                   "main_target": [bm.loc[slug[m], "tf"] for m in abl.model_name], "main_degree": [bm.loc[slug[m], "degree"] for m in abl.model_name],
                   "main_span": [bm.loc[slug[m], "span"] for m in abl.model_name], "main_val_rmse": [bm.loc[slug[m], "val_rmse"] for m in abl.model_name],
                   "main_test_rmse": abl.test_rmse_utama, "anom_val_rmse": abl.val_rmse, "anom_test_rmse": abl.test_rmse,
                   "anom_delta_test": abl.delta_test_vs_tahap_sebelumnya, "anom_dm_stat": abl.dm_stat_vs_tahap_sebelumnya, "anom_dm_p": abl.dm_p_vs_tahap_sebelumnya,
                   "new_selected_features": abl.fitur_baru_terpilih})
table("tab06_ablation", ab, "Ablation of ST-MARS: main runs and anomaly-locked control (DM vs. previous stage)", 3)

# Benchmark with BH-adjusted DM p-values
tst = final[final.split == "test"].set_index("slug")
val_ = final[final.split == "val"].set_index("slug")
bh = pd.Series(stats.false_discovery_control(tst.dm_p.dropna().values, method="bh"), index=tst.dm_p.dropna().index)
# index= pins every column to the slug order (bh covers 11 slugs only)
bench = pd.DataFrame({"model": [MODELS[m] for m in tst.index], "val_rmse": val_.loc[tst.index, "rmse"].values, "test_rmse": tst.rmse, "test_mae": tst.mae,
                      "test_r2": tst.r2, "skill_score": tst.skill_score, "rmse_el_nino": tst.rmse_elnino, "f1_dry_p15": tst.f1_dry_p15, "f1_wet_p85": tst.f1_wet_p85,
                      "resid_morans_i": tst.resid_morans_i, "dm_stat_vs_st_mars": tst.dm_stat_vs_st_mars, "dm_p": tst.dm_p, "dm_p_bh": bh}, index=tst.index).sort_values("test_rmse")
assert bench.loc["st_mars", "model"] == "ST-MARS" and np.isnan(bench.loc["st_mars", "dm_p"])
table("tab07_benchmark_test", bench, "Test-period (2023–2025) accuracy of 12 models; DM-HLN vs. ST-MARS with Benjamini–Hochberg adjustment", 3)

# ============================================================ TABLES (new statistical analyses)
# Residual diagnostics on test
def ljung_box(e, h=6):
    e = e - e.mean(); n = len(e); r = np.array([e[k:] @ e[:-k] for k in range(1, h + 1)]) / (e @ e)
    q = n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, h + 1)))
    return stats.chi2.sf(q, h)
# Self-check: white noise should rarely reject, AR(1) phi=0.8 should
_rng = np.random.default_rng(SEED); _ar = np.zeros(200)
for _t in range(1, 200): _ar[_t] = .8 * _ar[_t - 1] + _rng.normal()
assert ljung_box(_rng.normal(size=200)) > .01 and ljung_box(_ar) < 1e-6
rd = []
for m in MODELS:
    t = P[m][P[m].split == "test"].sort_values(["grid_id", "date"])
    lb = t.groupby("grid_id").residual.apply(lambda e: ljung_box(e.values))
    sw = t.groupby("grid_id").residual.apply(lambda e: stats.shapiro(e.values).pvalue)
    jb = stats.jarque_bera(t.residual)
    lev = stats.levene(*[g.values for _, g in t.groupby("grid_id").residual], center="median")
    rd.append(dict(model=MODELS[m], resid_mean=t.residual.mean(), resid_skewness=stats.skew(t.residual), resid_excess_kurtosis=stats.kurtosis(t.residual),
                   jarque_bera=jb.statistic, jarque_bera_p=jb.pvalue, cells_reject_shapiro_bh=int((stats.false_discovery_control(sw) < .05).sum()),
                   cells_reject_ljung_box6_bh=int((stats.false_discovery_control(lb) < .05).sum()), brown_forsythe_levene=lev.statistic, brown_forsythe_levene_p=lev.pvalue))
table("tab08_residual_diagnostics", pd.DataFrame(rd), "Residual diagnostics on test (pooled JB; per-cell Shapiro–Wilk and Ljung–Box Q(6), BH, of 44 cells; Brown–Forsythe across cells)", 4)

# Interval calibration: Kupiec LR_uc, Christoffersen LR_ind / LR_cc, pinball loss; Gaussian interval as parametric reference
def kupiec_christoffersen(t, alpha=ALPHA):
    miss = ~((t.y_true >= t.lo) & (t.y_true <= t.hi))
    n, x = len(miss), int(miss.sum()); ph = x / n
    lr_uc = -2 * (xlogy(n - x, 1 - alpha) + xlogy(x, alpha) - xlogy(n - x, 1 - ph) - xlogy(x, ph))
    # Transitions counted within each cell's monthly sequence, pooled across cells
    c = np.zeros((2, 2))
    for _, g in t.assign(miss=miss.values).sort_values(["grid_id", "date"]).groupby("grid_id"):
        s = g.miss.values.astype(int); np.add.at(c, (s[:-1], s[1:]), 1)
    p01, p11, p1 = c[0, 1] / c[0].sum(), c[1, 1] / c[1].sum(), c[:, 1].sum() / c.sum()
    lr_ind = -2 * (xlogy(c[:, 0].sum(), 1 - p1) + xlogy(c[:, 1].sum(), p1)
                   - xlogy(c[0, 0], 1 - p01) - xlogy(c[0, 1], p01) - xlogy(c[1, 0], 1 - p11) - xlogy(c[1, 1], p11))
    return dict(misses=x, kupiec_lr_uc=lr_uc, kupiec_p=stats.chi2.sf(lr_uc, 1), christoffersen_lr_ind=lr_ind, christoffersen_ind_p=stats.chi2.sf(lr_ind, 1),
                christoffersen_lr_cc=lr_uc + lr_ind, christoffersen_cc_p=stats.chi2.sf(lr_uc + lr_ind, 2), p_miss_after_hit=p01, p_miss_after_miss=p11)
# Self-check: exact 10% i.i.d. misses should not reject unconditional coverage
_t = pd.DataFrame({"grid_id": "x", "date": range(5000), "y_true": (_rng.random(5000) < .1).astype(float) * 2, "lo": 0.0, "hi": 1.0})
assert kupiec_christoffersen(_t)["kupiec_p"] > .01 and kupiec_christoffersen(_t)["christoffersen_ind_p"] > .01

def gaussian(m):
    p = P[m]; s = p.loc[p.split == "val", "residual"].std(); t = p[p.split == "test"].copy()
    q = stats.norm.ppf(1 - ALPHA / 2) * s
    return t.assign(lo=np.clip(t.y_pred - q, 0, None), hi=t.y_pred + q)
cal = []
for m in MODELS:
    for meth, lab in [("gaussian", "Gaussian ±1.645σ_val"), ("split", "Split CP"), ("acp", "ACP"), ("acp_norm", "ACP-n")]:
        t = gaussian(m) if meth == "gaussian" else INT[(INT.slug == m) & (INT.method == meth)]
        w = t.hi - t.lo
        wk = w + 2 / ALPHA * ((t.lo - t.y_true).clip(lower=0) + (t.y_true - t.hi).clip(lower=0))
        # Interval ends read as the 5% and 95% predictive quantiles
        pin = lambda q, tau: np.mean(np.maximum(tau * (t.y_true - q), (tau - 1) * (t.y_true - q)))
        cal.append(dict(model=MODELS[m], method=lab, picp=1 - ((t.y_true < t.lo) | (t.y_true > t.hi)).mean(), mpiw=w.mean(), winkler=wk.mean(),
                        pinball_q05=pin(t.lo, .05), pinball_q95=pin(t.hi, .95), **kupiec_christoffersen(t)))
cal = pd.DataFrame(cal)
chk = cal[cal.method == "ACP-n"].set_index("model").picp
assert np.allclose(chk.values, [tst.loc[s, "picp_acp_norm"] for s in MODELS]), "PICP differs from NB 07"
table("tab09_interval_calibration", cal, "90% interval calibration on test: coverage, width, Winkler, pinball loss, Kupiec and Christoffersen tests", 4)

# ACP sensitivity (gamma, normalization scale)
g_ = pd.read_csv(TAB / "acp_gamma_sensitivity_st_mars.csv").replace({"method": {"acp": "ACP", "acp_norm": "ACP-n"}})
table("tab10a_acp_gamma_sensitivity", g_, "ST-MARS ACP sensitivity to step size gamma", 3)
ns = pd.read_csv(TAB / "acp_normalization_sensitivity_st_mars.csv")
ns["skala"] = ["none (global ACP)", "SD of train rainfall per cell (main)", "SD of train residual per cell", "val RMSE per cell", "SD of train rainfall per cell x month"]
table("tab10b_acp_scale_sensitivity", ns.set_axis(["normalization_scale", "picp", "mpiw", "winkler", "picp_cell_min", "picp_cell_max", "picp_cell_sd", "picp_J09_J13_J16"], axis=1),
      "ST-MARS ACP-n sensitivity to the normalization scale", 3)

# ST-MARS knots, importance, SHAP ranking
ev = pd.read_csv(TAB / "evimp_st_mars.csv")
kn = knots.assign(hinge=lambda k: k.hinge.str.replace("- -", "+ ", regex=False)).merge(ev[["var", "nsubsets", "gcv"]], on="var", how="left")
table("tab11_st_mars_terms", kn[["term", "var", "knot", "coef", "hinge", "nsubsets", "gcv"]].rename(columns={"var": "variable", "nsubsets": "evimp_nsubsets", "gcv": "evimp_gcv"}),
      "Selected ST-MARS hinge terms (anomaly target, minspan = endspan = 528) with variable importance", 3)
table("tabS1_shap_ranking", pd.read_csv(TAB / "shap_ranking_lightgbm.csv").head(12), "LightGBM mean |SHAP| on test (mm/month), top 12", 2)

# Complexity and runtime: R models from scripts/05, Python refits timed here
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
t0 = time.time()
# ST-Ridge best target/alpha re-selected on val exactly as NB 01
TG = {"raw": (lambda d: d.precip_mm_month, lambda z, d: z), "anom": (lambda d: d.precip_mm_month - d.clim_train, lambda z, d: z + d.clim_train)}
alphas = np.logspace(-2, 4, 25)
vr = {(t_, a): rmse(np.clip(TG[t_][1](make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(feat.loc[tr, PRED], TG[t_][0](feat[tr])).predict(feat.loc[va, PRED]), feat[va]), 0, None), y[va]) for t_ in TG for a in alphas}
bt_, ba = min(vr, key=vr.get)
t0 = time.time(); rid = make_pipeline(StandardScaler(), Ridge(alpha=ba)).fit(feat.loc[tr, PRED], TG[bt_][0](feat[tr])); tr_sec = time.time() - t0
assert np.allclose(np.clip(TG[bt_][1](rid.predict(feat[PRED]), feat), 0, None), P["st_ridge"].y_pred, atol=1e-6)
RUNTIME["st_ridge"] = (tr_sec, len(PRED) + 1, "coefficients", f"target={bt_}, alpha={ba:.3g}")
# Hybrid second stage refit (NB 05 best config)
hb = pd.read_csv(TAB / "tuning_hybrid.csv").iloc[0]
Xh = feat[PRED].assign(yhat_st_mars=P["st_mars"].y_pred.values); eh = P["st_mars"].residual
t0 = time.time()
hm = lgb.LGBMRegressor(max_depth=int(hb.max_depth), min_child_samples=int(hb.min_child_samples), learning_rate=hb.learning_rate, n_estimators=3000, num_leaves=31,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, deterministic=True, force_row_wise=True, verbose=-1).fit(
    Xh[tr], eh[tr], eval_X=(Xh[va],), eval_y=(eh[va],), callbacks=[lgb.early_stopping(100, verbose=False)])
hsec = time.time() - t0
assert np.allclose(np.clip(P["st_mars"].y_pred + hm.predict(Xh), 0, None), P["hybrid_st_mars_lgbm"].y_pred, atol=1e-6)
rr = pd.read_csv(TAB / "paper_runtime_r.csv").set_index("slug")
RUNTIME["hybrid_st_mars_lgbm"] = (rr.loc["st_mars", "fit_seconds"] + hsec, rr.loc["st_mars", "complexity"] + hm.best_iteration_ * 2 ** int(hb.max_depth),
                                  "ST-MARS terms + LGBM leaves (upper bound)", f"ST-MARS + {hm.best_iteration_} trees, depth {int(hb.max_depth)}")
RUNTIME["climatology"] = (0.0, 44 * 12, "cell-month means", "train 2000–2019 mean")
RUNTIME["snaive"] = (0.0, 0, "none", "y_{t-12}")
for s, r in rr.iterrows(): RUNTIME[s] = (r.fit_seconds, r.complexity, r.complexity_unit, r.config)
cx = pd.DataFrame([dict(model=MODELS[m], language="R" if m in rr.index else "Python", fit_seconds=RUNTIME[m][0], complexity=RUNTIME[m][1], complexity_unit=RUNTIME[m][2],
                        configuration=RUNTIME[m][3], test_rmse=tst.loc[m, "rmse"]) for m in MODELS])
table("tab12_complexity_runtime", cx, "Model complexity and single-fit wall-clock time on CPU (ST-KAN: training time of the selected tuning run)", 2)

# Supplementary sensitivities
s15 = pd.read_csv(TAB / "sensitivity_2015_st_mars.csv")
s15["varian"] = ["main: train 2001–2019, climatology 2000–2019", "+ post-2015 dummy", "train 2015–2019 only", "climatology from 2015–2019"]
table("tabS2_sensitivity_2015", s15.set_axis(["variant", "nprune", "val_rmse", "test_rmse", "test_rmse_J09_J13_J16", "test_rmse_other_41", "test_bias_J09_J13_J16", "post2015_selected"], axis=1),
      "ST-MARS sensitivity to the 2015 MERRA-2 level shift", 3)
table("tabS3_sensitivity_spatial_lag_anom", pd.read_csv(TAB / "sensitivity_spatial_lag_anom.csv"), "ST-MARS sensitivity to an anomaly spatial lag (DM vs. main ST-MARS)", 3)
dec_t = dec.assign(island_share=dec.island / dec.mse).reset_index().rename(columns={"index": "model", "mse": "test_mse", "island": "island_wide_mse", "local": "local_mse"})
table("tabS4_mse_decomposition", dec_t, "Test MSE decomposition into island-wide (synchronous) and local components", 3)

# Markdown preview of every table
with open(OUTT / "all_tables.md", "w", encoding="utf-8") as f:
    f.write("# Paper tables (generated by scripts/06_paper_figures_tables.py)\n")
    for name, (title, df) in TABLES.items():
        f.write(f"\n## {name}: {title}\n\n| " + " | ".join(df.columns) + " |\n|" + "---|" * df.shape[1] + "\n")
        for r in df.astype(object).fillna("").astype(str).itertuples(index=False): f.write("| " + " | ".join(r) + " |\n")
print(len(list(OUTF.glob("*.png"))), "figures |", len(TABLES), "tables ->", OUTF.parent)
