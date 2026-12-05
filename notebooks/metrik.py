"""Prediksi & metrik seragam PRD §2.4–2.5 untuk semua notebook Python."""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR, TAB_DIR = ROOT / "results/predictions", ROOT / "results/tables"
SPLITS = ["train", "val", "test"]
ID = ["grid_id", "grid_row", "grid_col", "wilayah", "subregion", "date", "year", "month", "split", "precip_mm_month"]

_raw = pd.read_csv(ROOT / "data_mentah/rainfall_jawa_grid_2000_2025.csv")
# Klimatologi bulanan per grid dari train 2000–2019, acuan Skill Score
CLIM = _raw[_raw.split == "train"].groupby(["grid_id", "month"]).precip_mm_month.mean().rename("clim")
Q = pd.read_csv(ROOT / "data_fitur/train_quantiles_per_grid.csv").set_index("grid_id")
W = pd.read_csv(ROOT / "data_fitur/W_queen.csv", index_col=0)


def make_pred(feat, y_pred, name):
    p = feat[["grid_id", "date", "year", "month", "subregion", "split"]].copy()
    p["y_true"], p["y_pred"] = feat.precip_mm_month.values, np.clip(np.asarray(y_pred, float), 0, None)
    p["residual"], p["model_name"] = p.y_true - p.y_pred, name
    return p.reset_index(drop=True)


def _recall_f1(t, p):
    tp = (t & p).sum()
    rec, prec = tp / max(t.sum(), 1), tp / max(p.sum(), 1)
    return rec, (2 * prec * rec / (prec + rec) if prec + rec else 0.0)


def resid_moran(d, n_perm=999, seed=42):
    # Rata-rata Moran's I residual per bulan; p dari permutasi label grid yang sama untuk semua bulan
    R = d.pivot(index="date", columns="grid_id", values="residual")[W.index].values
    def stat(Z):
        Z = Z - Z.mean(1, keepdims=True)
        return np.mean(np.einsum("ti,ij,tj->t", Z, W.values, Z) / (Z ** 2).sum(1))
    I, rng = stat(R), np.random.default_rng(seed)
    sims = np.array([stat(R[:, rng.permutation(R.shape[1])]) for _ in range(n_perm)])
    return I, (1 + (sims >= I).sum()) / (n_perm + 1)


def evaluate(pred):
    d = pred.join(CLIM, on=["grid_id", "month"]).join(Q, on="grid_id")
    rows = []
    for s in SPLITS:
        x = d[d.split == s]
        mse = ((x.y_true - x.y_pred) ** 2).mean()
        rd, fd = _recall_f1(x.y_true < x.p15_train, x.y_pred < x.p15_train)
        rw, fw = _recall_f1(x.y_true > x.p85_train, x.y_pred > x.p85_train)
        I, p = resid_moran(x)
        rows.append(dict(model_name=x.model_name.iat[0], split=s, rmse=np.sqrt(mse), mae=(x.y_true - x.y_pred).abs().mean(),
                         r2=1 - mse / x.y_true.var(ddof=0), skill_score=1 - mse / ((x.y_true - x.clim) ** 2).mean(),
                         recall_dry_p15=rd, f1_dry_p15=fd, recall_wet_p85=rw, f1_wet_p85=fw, resid_morans_i=I, resid_morans_p=p))
    return pd.DataFrame(rows)


def export(pred, met, slug):
    PRED_DIR.mkdir(parents=True, exist_ok=True); TAB_DIR.mkdir(parents=True, exist_ok=True)
    pred.to_csv(PRED_DIR / f"pred_{slug}.csv", index=False)
    met.to_csv(TAB_DIR / f"metrics_{slug}.csv", index=False)
    # Baca ulang: angka di layar harus sama dengan CSV (DoD poin 4)
    assert np.allclose(pd.read_csv(TAB_DIR / f"metrics_{slug}.csv").select_dtypes("number"), met.select_dtypes("number"))
    return slug


if __name__ == "__main__":
    # Dipanggil notebook R: python metrik.py <slug>... membaca pred_<slug>.csv lalu menulis metrics_<slug>.csv
    import sys
    for slug in sys.argv[1:]:
        export(p := pd.read_csv(PRED_DIR / f"pred_{slug}.csv"), evaluate(p), slug)
        print("metrics_" + slug + ".csv")
