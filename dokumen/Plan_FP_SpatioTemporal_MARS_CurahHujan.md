# Plan Pengerjaan & Alur Analisis Final Project (FP) — Analisis Data Lanjut (Versi Final)

**Judul (ID):** Peramalan Spasio-Temporal Curah Hujan Pulau Jawa Menggunakan *Conformalized ST-MARS*, *Hybrid Residual ML*, dan Pembanding *Adaptive Spline* Modern (`SETAR-Forest` & `ST-KAN`)  
**Judul (EN):** *Spatio-Temporal Rainfall Forecasting in Java Using Conformalized ST-MARS, Hybrid Residual ML, and Modern Adaptive Spline Benchmarks*

| Atribut | Keterangan |
|---|---|
| **Tim** | `[Anda]` & **Akbar** |
| **Mata Kuliah** | Final Project — Analisis Data Lanjut (S2) |
| **Cakupan Data Final** | **Opsi B — 44 Sel Grid Kontinu Pulau Jawa & Madura** (2000–2025, sudah terunduh) |
| **Inovasi Metode Utama** | **Conformalized ST-MARS (ACP)** + **Hybrid ST-MARS–Residual LightGBM** |
| **Pembanding Modern** | **SETAR-Tree & SETAR-Forest (2023)**, **ST-KAN (2024–2025)**, & **LightGBM + SHAP** |
| **Status Saat Ini** | Data mentah, panel bersih (`13.728` baris, `0,0% missing`), & EDA spasial-temporal **Selesai** |

---

## 1. Latar Belakang *Upgrade* Metode & Evolusi ST-MARS (1991–2025)

Pada presentasi awal, dosen menyoroti bahwa **ST-MARS (Xu dkk., 2013)** merupakan metode yang sudah ada sejak 2013 sehingga perlu diperkuat dengan perkembangan metodologi terbaru. Untuk menjawab hal tersebut secara ilmiah, proyek ini memetakan evolusi keluarga **MARS** sekaligus memposisikan kontribusi mutakhirnya:

| Era | Varian / Perkembangan | Ide Utama & Keterbatasan |
|---|---|---|
| **1991** | **MARS Klasik** (Friedman, 1991) | Regresi non-parametrik adaptif berbasis fungsi *hinge* (*knot*) + *GCV pruning* untuk data tabular non-spasial. |
| **2013** | **ST-MARS** (Xu, Kong, & Liu, IEEE ITSC) | Memasukkan *lag* ruang–waktu antar-lokasi. Terbatas pada **prediksi titik (*point forecast*)** dengan parameter global. |
| **2014** | **ST-BMARS** (Xu dkk., IEEE TITS) | Menambahkan inferensi Bayesian (MCMC) untuk mengukur ketidakpastian, namun komputasinya berat. |
| **2023** | **SAR-MARS & `MARSGWR`** (Paul dkk.; *DSL*) | Menggabungkan MARS dengan bobot spasial eksplisit / GWR untuk menangkap heterogenitas spasial (*spatial non-stationarity*). |
| **2024–2025** | **Upgrade Proyek Ini:** **Conformalized ST-MARS (ACP) + Hybrid Residual + ST-KAN** | Mengatasi dua kelemahan ST-MARS 2013 sekaligus: (1) **Hybrid ST-MARS + Residual LightGBM** menyerap sisa pola lokal antar-grid; (2) **Adaptive Conformal Prediction / ACP (Zaffran dkk., 2022)** menghasilkan **interval prediksi 90% terkalibrasi** bebas-asumsi distribusi tanpa MCMC; (3) diadu langsung dengan evolusi *adaptive spline* terbaru di *deep learning*, yaitu **ST-KAN (2024–2025)** dan **SETAR-Forest (2023)**. |

---

## 2. Rumusan Masalah (4 Pertanyaan Utama)

1. **RQ1 — *Ablation Study* (Kontribusi Ruang–Waktu–Iklim):**  
   Apakah penambahan variabel meteorologi lokal, indeks iklim global (`Niño 3.4` & `DMI`), dan *spatial lag* ($W y_{t-1}$) meningkatkan akurasi MARS secara bertingkat dan signifikan (`MARS-T` $\rightarrow$ `MARS-TM` $\rightarrow$ `MARS-TMC` $\rightarrow$ `ST-MARS`)?
2. **RQ2 — Akurasi Titik & Evolusi *Adaptive Splines*:**  
   Bagaimana performa `ST-MARS` dan `Hybrid ST-MARS + Residual LightGBM` dibandingkan **SETAR-Tree / SETAR-Forest (2023)**, **ST-KAN (2024–2025)**, dan **LightGBM**, baik pada kondisi normal maupun saat **El Niño 2023/2024**?
3. **RQ3 — Kuantifikasi Ketidakpastian (*Uncertainty via ACP*):**  
   Apakah **Conformalized ST-MARS (ACP)** mampu menghasilkan interval prediksi 90% yang terkalibrasi (`PICP ≈ 90%`) dan tajam (`MPIW` & *Winkler Score* rendah) melampaui pergeseran rezim *La Niña* (`Val 2020–2022`) menuju *El Niño* (`Test 2023–2025`)?
4. **RQ4 — Interpretabilitas Fisik:**  
   Nilai ambang batas (*knot*) dan interaksi ruang–ENSO/IOD apa saja yang ditemukan `ST-MARS`, dan sejauh mana konsistensinya dengan ranking **SHAP** (LightGBM) serta kurva B-spline pada **ST-KAN**?

---

## 3. Spesifikasi Data Aktual (Sudah Terunduh & Terverifikasi)

* **Berkas Panel Tersimpan:** [rainfall_jawa_grid_2000_2025.csv](../data_mentah/rainfall_jawa_grid_2000_2025.csv)  
* **Ringkasan Statistik JSON:** `java_dataset_summary.json` (belum ada di folder ini)

| Komponen | Hasil Aktual Terverifikasi |
|---|---|
| **Cakupan Spasial** | **44 sel grid kontinu MERRA-2** ($0{,}5^\circ \times 0{,}625^\circ \approx 55 \times 69\text{ km}$) menutupi daratan Pulau Jawa & Madura (**44/44 sel grid unik**, 1 komponen *Queen-connected*). |
| **Rentang & Ukuran** | Jan 2000 – Des 2025 (**312 bulan** $\times$ 44 grid = **13.728 baris**, 22 kolom), **0,0% *missing value***. |
| **Split Kronologis** | **Train:** 2000–2019 (`10.560` baris) \| **Validation:** 2020–2022 (`1.584` baris, *triple-dip La Niña*) \| **Test:** 2023–2025 (`1.584` baris, **El Niño kuat 2023/2024**). |
| **Statistik Target** | `precip_mm_month`: rata-rata **187,13 mm/bln**, median **176,39 mm/bln**, SD **141,44 mm/bln**, rentang **0,00 – 1.024,24 mm/bln**. |
| **Gradien Barat–Timur** | **Banten & Jabar:** `211,78 mm/bln` (terbasah: `J09/Sukabumi` `272,42 mm`) $\rightarrow$ **Jateng & DIY:** `195,24 mm/bln` $\rightarrow$ **Jatim & Madura:** `158,70 mm/bln` (terkering: `J44/Banyuwangi` `139,15 mm`). |
| **Global Moran's I** | Rata-rata 26 thn: **Queen `0,7324`**, **kNN4 `0,7764`**, **IDW `0,3369`** ($p = 0{,}0001$). Kemarau Agustus: **Queen `0,9040`**, **kNN4 `0,9075`** ($p = 0{,}0001$). |
| **Korelasi ENSO/IOD** | Musim kemarau–transisi (**Jul–Nov**): `Niño 3.4` $r = -0{,}5329$ (`lag 0`), $-0{,}5032$ (`lag 1`), $-0{,}4033$ (`lag 2`); `DMI` $r = -0{,}5803$ (`lag 0`), $-0{,}5241$ (`lag 1`), $-0{,}3976$ (`lag 2`), seluruhnya $p < 0{,}001$. |

---

## 4. Diagram Alur Analisis (*End-to-End Pipeline*)

```mermaid
flowchart TD
    A["Data Aktual 44 Grid Jawa (2000-2025): NASA POWER + NOAA PSL (0% Missing)"] --> B["Pra-pemrosesan & Split Kronologis (Train 2000-19 | Val 2020-22 | Test 2023-25)"]
    B --> C["Uji Prasyarat & Rekayasa Fitur (<= t-1): Matriks W (Queen, IDW, kNN4), Moran's I, Lag Temporal & Spatial, Vektor (u,v), ENSO/IOD Lag 1-3"]
    C --> D["Export 1 Berkas Fitur Bersama: data/processed/dataset_st_features.csv"]
    D --> E["Jalur A (R): Ablation ST-MARS (T -> TM -> TMC -> ST-MARS) + SETAR-Tree & SETAR-Forest (2023)"]
    D --> F["Jalur B (Python): Hybrid ST-MARS + Residual LightGBM, LightGBM + SHAP, & ST-KAN (2024-2025)"]
    E --> G["Adaptive Conformal Prediction (ACP, Zaffran dkk. 2022): Interval Prediksi 90% Adaptif pada Val -> Test"]
    F --> G
    G --> H["Evaluasi 2 Lapisan: Titik (RMSE, MAE, R2, SS, Ekstrem, DM Test, Residual Moran's I) + Interval (PICP, MPIW, Winkler) + Bedah Knot vs SHAP vs B-Spline"]
```

---

## 5. Tahapan Analisis & Formulasi Matematis Ringkas

### Tahap 1 — Matriks Bobot Spasial ($W$) & Rekayasa Fitur Anti-*Leakage*
Seluruh fitur prediktor untuk meramalkan $y_{i,t}$ diambil pada waktu $\le t-1$:
* **Matriks Bobot Spasial ($W$, *row-standardized*):** Uji tiga skema pada 44 grid Jawa:
  1. **Queen Contiguity ($W_{\text{Queen}}$):** $w_{ij}^* = 1$ jika $\max(|\Delta r|, |\Delta c|) = 1$ (grid bersinggungan langsung).
  2. **IDW ($W_{\text{IDW}}$):** $w_{ij}^* = 1/d_{ij}$ (jarak Haversine).
  3. **kNN ($W_{\text{kNN4}}$):** 4 tetangga terdekat.
* **5 Kelompok Fitur (`dataset_st_features.csv`):**
  1. *Temporal Lag:* $y_{i,t-1}, y_{i,t-2}, y_{i,t-3}, y_{i,t-12}$, serta *rolling mean* 3 bulan.
  2. *Spatial-Temporal Lag:* $S_{i,t-1} = \sum_{j \neq i} w_{ij} y_{j,t-1}$ dan $S_{i,t-2}$.
  3. *Meteorologi Lokal ($t-1$):* `T2M`, `RH2M`, `PS`, `WS10M`, serta komponen vektor angin $u = \text{WS10M}\sin\theta$, $v = \text{WS10M}\cos\theta$.
  4. *Indeks Iklim Global:* `nino34` dan `dmi` pada lag $t-1, t-2, t-3$.
  5. *Spasial Statis & Musiman:* `lat`, `lon`, `elevation_m`, $\sin(2\pi m/12)$, $\cos(2\pi m/12)$.
* **Distribusi Target:** Uji skala asli ($\hat{y} \ge 0$) vs transformasi $\log(1+y)$ atau $\sqrt{y}$ (dievaluasi pada skala mm asli).

### Tahap 2 — Model Utama & *Upgrade* Inovasi
1. **ST-MARS (R: `earth`) + *Ablation Study* (RQ1):**
   $$\hat{y}_{i,t}^{\text{ST-MARS}} = \beta_0 + \sum_{m=1}^{M} \beta_m B_m(\mathbf{x}_{i,t-1})$$
   di mana $B_m$ adalah produk fungsi *hinge* $\max(0, x-c)$ / $\max(0, c-x)$ dengan `degree = 1` vs `degree = 2` (interaksi otomatis seperti `nino34 × lon` atau `spatial_lag × RH2M`), diseleksi lewat *backward pruning* GCV dan *tuning* `nprune` di data *Validation*.
2. **Hybrid `ST-MARS + Residual LightGBM` (Python):**
   * Tahap 1: `ST-MARS` memprediksi komponen struktur utama yang *interpretable* ($\hat{y}^{\text{ST-MARS}}_{i,t}$).
   * Tahap 2: `LightGBM` dilatih memodelkan residual $e_{i,t} = y_{i,t} - \hat{y}^{\text{ST-MARS}}_{i,t}$ menggunakan fitur spasial & lokal untuk menangkap heterogenitas lokal yang tersisa:
     $$\hat{y}_{i,t}^{\text{Hybrid}} = \max\!\left(0,\; \hat{y}_{i,t}^{\text{ST-MARS}} + \hat{e}_{i,t}^{\text{LGBM}}\right)$$
3. **Conformalized ST-MARS via *Adaptive Conformal Prediction* (ACP, Zaffran dkk. 2022):**
   * Diinisialisasi pada residual kalibrasi *Validation set* ($s_{i,t} = |y_{i,t} - \hat{y}_{i,t}|$), lalu diperbarui secara adaptif per langkah waktu $t$ di *Test set* untuk menjaga cakupan target $1 - \alpha = 90\%$ meskipun rezim berubah ke El Niño 2023/2024:
     $$\alpha_{t+1} = \alpha_t + \gamma \left(\alpha - \text{err}_t\right), \qquad \text{err}_t = \mathbf{1}\!\left(y_t \notin \hat{C}_t\right)$$
     $$\hat{C}_{i,t} = \left[\max\!\left(0,\; \hat{y}_{i,t} - q_{1-\alpha_t}\right),\;\; \hat{y}_{i,t} + q_{1-\alpha_t}\right]$$
   * ACP diterapkan seragam pada `ST-MARS`, `Hybrid`, `SETAR-Forest`, `LightGBM`, dan `ST-KAN` untuk perbandingan interval yang adil.

### Tahap 3 — Pembanding Modern (2023–2025)
1. **`SETAR-Tree` & `SETAR-Forest` (Godahewa dkk., 2023 — R `setartree`):** Model *piecewise linear threshold tree* dan *ensemble*-nya untuk deret waktu global lintas 44 grid.
2. **`ST-KAN` (*Spatio-Temporal Kolmogorov-Arnold Network*, 2024–2025 — Python PyTorch):** Mengganti fungsi aktivasi tetap MLP dengan *learnable B-splines* di tiap bobot koneksi; menjadi pembanding langsung evolusi *adaptive splines* modern (*black-box/semi-interpretable* DL) melawan *hinge splines* klasik `ST-MARS` pada `dataset_st_features.csv` yang sama.
3. **`LightGBM + SHAP` (Python):** *Benchmark gradient boosting* tabular sekaligus pembanding interpretabilitas fitur.

### Tahap 4 — Evaluasi 2 Lapisan & Diagnostik
* **Lapisan 1 — Prediksi Titik:** `RMSE`, `MAE`, $R^2$, **Skill Score** vs klimatologi ($\text{SS} = 1 - \frac{\text{MSE}_{\text{model}}}{\text{MSE}_{\text{klimatologi}}}$), deteksi ekstrem ($< P_{15}$ kering & $> P_{85}$ basah: **Recall & F1-Score**), **Uji Diebold-Mariano**, dan **Residual Moran's I** (`MARS-T` vs `ST-MARS` vs `Hybrid`).
* **Lapisan 2 — Interval Prediksi (ACP):** **PICP** (*Prediction Interval Coverage Probability*, target 90%), **MPIW** (*Mean Prediction Interval Width*), dan **Winkler Score**.
* **Bedah Interpretabilitas:** Ekstraksi *knot* & interaksi kunci `ST-MARS`, perbandingan ranking `evimp` vs `SHAP` vs bentuk kurva B-spline `ST-KAN`, serta peta spasial RMSE & *coverage* 44 grid Pulau Jawa.

---

## 6. Pembagian Kerja Tim (2 Jalur Paralel) & Timeline

| Jalur | Fokus & Tugas Utama | *Tools / Packages* |
|---|---|---|
| **Jalur A (R)** | • Uji prasyarat spasial (Queen, IDW, kNN4), Moran's I, ACF/PACF, Uji Terasvirta/BDS<br>• *Ablation Study* `MARS-T` $\rightarrow$ `ST-MARS` (`earth`) + ekstraksi prediksi *Train/Val/Test* & *knot* (`evimp`)<br>• Training & tuning `SETAR-Tree` & `SETAR-Forest` (`setartree`)<br>• Uji Diebold-Mariano (`forecast`) & Residual Moran's I | R: `spdep`, `tseries`, `earth`, `setartree`, `forecast` |
| **Jalur B (Python)** | • Bangun **`dataset_st_features.csv`** (anti-*leakage*) dari [rainfall_jawa_grid_2000_2025.csv](../data_mentah/rainfall_jawa_grid_2000_2025.csv)<br>• Training `LightGBM + SHAP` & **`Hybrid ST-MARS + Residual LightGBM`**<br>• Training **`ST-KAN`** (PyTorch B-spline network)<br>• Implementasi **ACP** (untuk seluruh model), evaluasi PICP/MPIW/Winkler, deteksi ekstrem, & peta 44 grid Jawa | Python: `pandas`, `numpy`, `scipy`, `lightgbm`, `shap`, `torch`, `matplotlib` |

### Timeline 4 Minggu
| Minggu | Status / Kegiatan | Luaran |
|---|---|---|
| **Minggu 1** | Penarikan data 44 grid Jawa + NOAA, cek grid unik, Moran's I, presentasi proposal & revisi metode dosen | **Selesai** ([rainfall_jawa_grid_2000_2025.csv](../data_mentah/rainfall_jawa_grid_2000_2025.csv), `java_dataset_summary.json` (belum ada di folder ini)) |
| **Minggu 2** | Skrip `03_build_st_features.py` $\rightarrow$ `dataset_st_features.csv`; uji prasyarat; jalankan *Ablation* `ST-MARS`, `SETAR-Tree`, & `SETAR-Forest` di R | `dataset_st_features.csv` + prediksi seluruh varian MARS & SETAR |
| **Minggu 3** | Jalankan `LightGBM + SHAP`, `Hybrid ST-MARS–LGBM`, & `ST-KAN` di Python; jalankan **ACP** untuk semua model; Uji DM & Residual Moran's I | Tabel evaluasi 2 lapisan (titik & interval) + hasil uji statistik |
| **Minggu 4** | Bedah *knot* `ST-MARS` vs `SHAP` vs kurva `ST-KAN`, peta RMSE & *coverage* 44 grid Jawa (termasuk El Niño 2023/2024), laporan & slide final | Laporan akhir & presentasi final siap kumpul |

---

## 7. Struktur Folder Proyek
```text
FP/
├── data/
│   ├── raw/                  # Hasil unduhan NASA POWER, NOAA PSL, & GeoJSON Indonesia
│   └── processed/            # rainfall_jawa_grid_2000_2025.csv & dataset_st_features.csv
├── scripts/
│   ├── 01b_download_java_grid.py     # (Selesai) Tarik & gabung 44 grid Jawa + NOAA
│   ├── 02b_generate_java_figures.py  # (Selesai) Grafik eksplorasi awal Pulau Jawa
│   ├── 03_build_st_features.py       # Susun W (Queen/IDW/kNN4) & fitur anti-leakage
│   ├── 04_models_mars_setar.R        # Ablation ST-MARS, SETAR-Tree, SETAR-Forest, & knot
│   ├── 05_models_hybrid_lgbm_kan.py  # LightGBM+SHAP, Hybrid ST-MARS-LGBM, & ST-KAN
│   └── 06_acp_and_evaluation.py      # ACP (interval 90%), DM test, Residual Moran's I, & peta
├── results/
│   ├── figures/              # Grafik eksplorasi, knot vs SHAP, kurva KAN, & peta 44 grid
│   └── tables/               # Tabel metrik titik & interval, uji DM, & Moran's I
└── Presentasi_FP_ADL_Final.pdf       # Slide presentasi LaTeX Beamer terbaru
```

---

## 8. Daftar Referensi Terverifikasi (1991–2025)
1. **Friedman, J. H. (1991).** Multivariate Adaptive Regression Splines. *The Annals of Statistics*, 19(1), 1–67.
2. **Xu, Y., Kong, Q.-J., & Liu, Y. (2013).** A Spatio-Temporal Multivariate Adaptive Regression Splines Approach for Short-Term Freeway Traffic Volume Prediction. *IEEE ITSC*. DOI: `10.1109/ITSC.2013.6728236`
3. **Xu, Y., Kong, Q.-J., Klette, R., & Liu, Y. (2014).** Accurate and Interpretable Bayesian MARS for Traffic Flow Prediction. *IEEE Trans. Intelligent Transportation Systems*, 15(6), 2457–2469. DOI: `10.1109/TITS.2014.2315794`
4. **Paul, N. C., dkk. (2023).** `MARSGWR`: A Hybrid Spatial Modeling Approach (*CRAN Package*). DOI: `10.32614/CRAN.package.MARSGWR`
5. **Yasmirullah, S. D. P., dkk. (2023).** A hybrid model of spatial autoregressive–multivariate adaptive generalized Poisson regression spline. *Decision Science Letters*. DOI: `10.5267/j.dsl.2023.7.004`
6. **Zaffran, M., Féron, O., Goude, Y., Josse, J., & Dieuleveut, A. (2022).** Adaptive Conformal Predictions for Time Series. *arXiv:2202.07282*. DOI: `10.48550/arXiv.2202.07282`
7. **Godahewa, R., Webb, G. I., Schmidt, D., & Bergmeir, C. (2023).** SETAR-Tree: a novel and accurate tree algorithm for global time series forecasting (*& SETAR-Forest*). *Machine Learning*. DOI: `10.1007/s10994-023-06316-x`
8. **Precipitation Downscaling / Prediction via KAN (2025).** *Journal of Environmental Management* (2025), DOI: `10.1016/j.jenvman.2025.124971`; serta *arXiv:2505.22686* (2025), DOI: `10.48550/arXiv.2505.22686`.
9. **Lundberg, S. M., & Lee, S.-I. (2017).** A unified approach to interpreting model predictions (SHAP). *NeurIPS 30*.
10. **Munandar, D., dkk. (2025).** Ensuring unbiasedness: foundational insights into integrating GSTARIMA and DNN models for rainfall prediction. *Connection Science*, 37(1). DOI: `10.1080/09540091.2025.2507179`
11. **ENSO & IOD Teleconnection in Java.** *Water*. DOI: `10.3390/w14020168`
