# Bahan diskusi FP ADL: ST-MARS curah hujan bulanan Jawa

Folder ini berisi seluruh pipeline final project dalam bentuk yang bisa dibaca dan dijalankan ulang: data, 8 notebook beserta penjelasannya, dan semua hasil. Model utamanya ST-MARS (Xu dkk., 2013) dengan dua pengembangan, yaitu Conformalized ST-MARS dengan ACP untuk interval prediksi dan Hybrid ST-MARS + Residual LightGBM. Pembandingnya SETAR-Tree/Forest, LightGBM + SHAP, dan ST-KAN.

Ringkasan angka dan jawaban RQ1 sampai RQ4 ada di `RINGKASAN_HASIL.md`. Baca berkas itu dulu kalau waktunya sedikit. Perbaikan Gelombang 1 dari laporan audit (ACP ternormalisasi, audit MERRA-2 vs CHIRPS, ablation kontrol, uji Terasvirta/BDS, rumus DM, dan rujukan) dirangkum di bagian akhir berkas itu.

## Struktur folder

```
FP_STMARS_Jawa/
├── README.md                  ← berkas ini
├── RINGKASAN_HASIL.md         ← hasil akhir, metode terpilih, penyimpangan dari Plan/PRD
├── Paper_Structure_IEEE_Access.md ← rancangan paper; §4 memetakan tiap tabel/gambar paper ke berkas dan kodenya
├── requirements.txt           ← paket Python (dipasang di venv)
├── dokumen/                   ← Plan (judul, RQ, metode, rujukan) dan PRD (spesifikasi notebook)
├── data_mentah/               ← rainfall_jawa_grid_2000_2025.csv: 44 grid MERRA-2 × 312 bulan
│                                 chirps_jawa_grid_2000_2025.csv: CHIRPS per sel, hanya untuk audit di NB 00
├── scripts/                   ← 04_unduh_chirps_jawa.py: mengunduh ulang CSV CHIRPS (perlu internet dan rasterio)
│                                 05_paper_r_extras.R, 06_paper_figures_tables.py: keluaran paper (lihat "Keluaran paper")
├── data_peta/                 ← garis pantai Natural Earth untuk peta
├── data_fitur/                ← keluaran NB 00: fitur spasio-temporal dan matriks bobot W
├── notebooks/                 ← 8 notebook + MD pendamping + metrik.py
└── results/
    ├── predictions/           ← pred_<model>.csv (13.200 baris per model) + interval conformal
    ├── tables/                ← metrics_<model>.csv, hasil tuning, knot, SHAP, tabel akhir
    ├── figures/               ← gambar notebook, berawalan nbNN_ (untuk diskusi, bukan untuk paper)
    └── paper/                 ← gambar (PNG 600 DPI + PDF) dan tabel berbahasa Inggris untuk naskah IEEE Access
```

## Alur data

```
data_mentah/rainfall_jawa_grid_2000_2025.csv
        │
        ▼
NB 00  persiapan data ─────────► data_fitur/dataset_st_features.csv, W_queen/knn4/idw.csv,
        │                         train_quantiles_per_grid.csv
        ▼
NB 01  baseline (Python)  ─┐
NB 02  ST-MARS (R)         │
NB 03  SETAR (R)           ├───► results/predictions/pred_<model>.csv
NB 04  LightGBM (Python)   │     results/tables/metrics_<model>.csv
NB 05  Hybrid (Python)     │     (metrik semuanya dihitung notebooks/metrik.py)
NB 06  ST-KAN (Python)    ─┘
        │
        ▼
NB 07  conformal + evaluasi akhir ─► results/tables/metrics_all_final.csv,
                                     results/predictions/intervals_conformal_test.csv
```

Setiap notebook model hanya membaca `data_fitur/` dan hanya menulis ke `results/`. Notebook R dan Python bertukar data lewat berkas CSV. Karena itu notebook 01 sampai 06 bisa dijalankan dalam urutan apa pun setelah NB 00, dengan dua pengecualian: NB 05 membutuhkan `pred_st_mars.csv` dari NB 02, dan NB 07 membutuhkan semua prediksi.

## Isi setiap notebook

Setiap notebook `NN_*.ipynb` hanya berisi kode. Penjelasannya ada di `NN_*.md` dengan nama yang sama: tujuan, teori dan persamaan, algoritma, dan panduan membaca output beserta angka hasilnya. Untuk belajar, buka MD dan notebook-nya berdampingan.

| NB | Bahasa | Isi | Pertanyaan yang dijawab |
|---|---|---|---|
| 00 | Python | Fitur lag waktu, spatial lag, indeks iklim, matriks W, uji *leakage*, Moran's I, audit pergeseran 2015 MERRA-2 vs CHIRPS | Apakah ada autokorelasi spasial yang perlu dimodelkan? Apakah datanya homogen? |
| 01 | Python | Klimatologi, Seasonal Naive, ST-Ridge | Berapa batas bawah yang harus dikalahkan? |
| 02 | R | Uji Terasvirta/BDS, ablasi MARS-T → MARS-TM → MARS-TMC → ST-MARS (utama dan kontrol target `anom`), knot dan *hinge*, sensitivitas 2015 | RQ1: apakah komponen spasial menambah akurasi? RQ4: di mana knot ENSO? |
| 03 | R | SETAR-Tree dan SETAR-Forest | RQ2: rezim tegas vs *hinge* kontinu |
| 04 | Python | LightGBM + TreeSHAP | RQ2 dan RQ4: model pohon modern dan tafsirannya |
| 05 | Python | Hybrid ST-MARS + Residual LightGBM | Apakah residual ST-MARS masih menyimpan pola? |
| 06 | Python | ST-KAN (B-spline terpelajari, PyTorch) | RQ2 dan RQ4: *spline* adaptif vs *hinge* |
| 07 | Python | Split conformal, ACP, dan ACP ternormalisasi per grid 90%, uji Diebold-Mariano, periode El Niño, peta | RQ3 dan tabel akhir |

`notebooks/metrik.py` adalah modul metrik bersama: RMSE, MAE, R², *Skill Score*, Recall dan F1 untuk bulan kering (P15) dan basah (P85), serta Residual Moran's I. Notebook R memanggilnya lewat baris perintah, jadi semua model dinilai dengan kode yang sama.

## Urutan membaca untuk diskusi

1. `RINGKASAN_HASIL.md`: gambaran besar dan angka akhir.
2. `notebooks/00_*.md`: bagaimana fitur dibentuk dan mengapa tidak ada *leakage*. Bagian ini paling sering ditanyakan.
3. `notebooks/02_*.md`: metode utama. Perhatikan alasan target anomali dan `endspan` 528.
4. `notebooks/07_*.md`: interval conformal dan ACP, inovasi utama.
5. MD lain (01, 03 sampai 06) sesuai kebutuhan untuk membandingkan model.

## Aturan yang berlaku di semua notebook

- Split kronologis: train 2000 sampai 2019, val 2020 sampai 2022, test 2023 sampai 2025.
- Prediktor untuk bulan $t$ hanya memakai informasi sampai bulan $t-1$. Klimatologi, ambang P15/P85, dan standarisasi dihitung dari train saja.
- *Tuning* di val. Test hanya dipakai sekali untuk evaluasi akhir.
- *Seed* 42. Prediksi dipotong $\ge 0$ dan dinilai dalam mm/bulan.

## Menjalankan ulang

Semua hasil sudah ada di `results/`, jadi notebook tidak perlu dijalankan untuk belajar. Kalau ingin menjalankan ulang, siapkan Python 3.12 dan R 4.5, lalu jalankan dari folder ini:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m ipykernel install --user --name fp-adl --display-name "Python (fp-adl)"
```

Di R, sekali saja:

```r
install.packages(c("earth", "setartree", "tseries", "IRkernel"))
IRkernel::installspec()
```

Buka notebook dengan Jupyter atau VS Code. Notebook Python memakai kernel `Python (fp-adl)`, sedangkan NB 02 dan 03 memakai kernel R. Notebook R memanggil `.venv/Scripts/python.exe` untuk menghitung metrik, jadi venv harus ada di folder ini. Jalur itu khusus Windows; di macOS atau Linux, ubah `PY` di sel Setup menjadi `.venv/bin/python`.

Perkiraan waktu di laptop biasa: NB 03 sekitar 20 sampai 30 menit, NB 06 sekitar 10 menit, NB 02 dan NB 07 sekitar 5 menit, dan notebook lain di bawah 5 menit.

NB 00 membaca CHIRPS dari `data_mentah/chirps_jawa_grid_2000_2025.csv`, jadi tidak perlu internet. Skrip `scripts/04_unduh_chirps_jawa.py` hanya diperlukan bila CSV itu ingin diunduh ulang (sekitar 5 menit, butuh paket `rasterio` yang sudah tercantum di `requirements.txt`).

## Keluaran paper

`results/paper/` berisi 7 gambar dan 18 tabel untuk naskah IEEE Access. Semuanya sudah jadi, jadi skrip di bawah hanya perlu dijalankan bila hasil notebook berubah. Jalankan dari folder ini setelah NB 00 sampai NB 07:

```powershell
Rscript scripts/05_paper_r_extras.R                          # ±5 menit
.\.venv\Scripts\python.exe scripts/06_paper_figures_tables.py # ±1 menit
```

Skrip R melatih ulang model MARS dan SETAR dengan konfigurasi terbaik dari CSV *tuning* untuk mengukur waktu *fit*, lalu menguji ST-MARS dengan *spatial lag* anomali. Skrip Python membuat semua gambar dan tabel, termasuk analisis baru: statistik deskriptif, VIF, diagnostik residual, uji Kupiec/Christoffersen, koreksi BH untuk DM, dan kompleksitas model. Angka yang dihitung ulang dicek dengan `assert` terhadap keluaran notebook, sehingga skrip berhenti bila ada yang tidak cocok. Daftar tabel/gambar, usulan *caption*, dan temuan tiap analisis ada di `Paper_Structure_IEEE_Access.md` §4.
