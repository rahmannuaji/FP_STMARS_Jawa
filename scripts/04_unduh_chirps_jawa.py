# Unduh CHIRPS v2.0 bulanan (COG, hanya jendela Jawa) lalu rata-ratakan per kotak sel MERRA-2 (0,5 x 0,625 derajat)
# Pakai dari root proyek: .venv\Scripts\python.exe scripts\04_unduh_chirps_jawa.py
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, rasterio
from rasterio.windows import from_bounds

URL = "/vsicurl/https://data.chc.ucsb.edu/products/CHIRPS/v2.0/global_monthly/cogs/chirps-v2.0.{y}.{m:02d}.cog"
OUT = "data_mentah/chirps_jawa_grid_2000_2025.csv"
grids = pd.read_csv("data_mentah/rainfall_jawa_grid_2000_2025.csv").drop_duplicates("grid_id")[["grid_id", "lat", "lon"]]
months = [(y, m) for y in range(2000, 2026) for m in range(1, 13)]

def one(ym):
    y, m = ym
    with rasterio.open(URL.format(y=y, m=m)) as src:
        rows = []
        for g in grids.itertuples():
            a = src.read(1, window=from_bounds(g.lon - 0.3125, g.lat - 0.25, g.lon + 0.3125, g.lat + 0.25, src.transform))
            # Laut bernilai -9999 di CHIRPS, jadi hanya piksel darat yang dirata-ratakan
            land = a[a >= 0]
            rows.append((g.grid_id, f"{y}-{m:02d}-01", land.mean() if land.size else np.nan, land.size))
    return rows

with ThreadPoolExecutor(8) as ex:
    out = pd.DataFrame([r for rows in ex.map(one, months) for r in rows], columns=["grid_id", "date", "chirps_mm_month", "n_land_px"])
out.sort_values(["grid_id", "date"]).to_csv(OUT, index=False)
print(out.shape, out.chirps_mm_month.isna().sum(), "sel tanpa piksel darat")
