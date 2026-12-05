# Product Requirements Document (PRD): Modular Jupyter Notebook Pipeline — Peramalan Curah Hujan Spasio-Temporal Pulau Jawa & Madura

| Atribut Dokumen | Keterangan |
|---|---|
| **Nama Produk** | *Modular Jupyter Notebook Pipeline — Peramalan Spasio-Temporal Curah Hujan Jawa & Madura (44 Grid MERRA-2, 2000–2025)* |
| **Versi & Status** | `v1.0` — Menunggu Persetujuan (*Ready for Review*) |
| **Tim Proyek** | `[Anda]` & **Akbar** (S2 Analisis Data Lanjut) |
| **Cakupan Data** | **44 Sel Grid Kontinu MERRA-2 Pulau Jawa & Madura** (`2000–2025`, `13.728` baris, `0,0%` *missing*) |
| **Rujukan Utama** | [Plan_FP_SpatioTemporal_MARS_CurahHujan.md](Plan_FP_SpatioTemporal_MARS_CurahHujan.md) |

---

## 1. Ringkasan Produk (*Product Overview*)

### 1.1 Latar Belakang & Tujuan
Untuk menjawab masukan dosen mengenai penguatan metode **ST-MARS (2013)** dengan pendekatan yang lebih mutakhir sekaligus memastikan setiap tahap pemodelan mudah dipahami, direproduksi, dan dijalankan sendiri oleh mahasiswa, alur analisis proyek ini dipecah menjadi **seri 8 Jupyter Notebook (`.ipynb`) modular** yang disusun **dari model paling sederhana hingga paling mutakhir**.

Setiap notebook dirancang sebagai modul mandiri (*self-contained*) yang tidak hanya berisi kode siap jalan, tetapi juga:
1. **Penjelasan teoritis & formulasi matematis** setiap metode,
2. **Algoritma langkah-demi-langkah / *pseudocode*** sebelum masuk ke sintaks,
3. **Kode bersih R / Python** yang langsung dapat dieksekusi sel demi sel oleh pengguna, serta
4. **Panduan membaca & menginterpretasikan output** untuk kebutuhan laporan akhir dan presentasi.

### 1.2 Prinsip Desain Utama
* **Bertahap (*Incremental Complexity*):** Dimulai dari *baseline* statistik paling sederhana (Klimatologi Bulanan, *Seasonal Naive*, dan *Ridge* Spasio-Temporal), lalu *ablation* `ST-MARS`, pembanding `SETAR-Tree/Forest` dan `LightGBM + SHAP`, berlanjut ke `Hybrid ST-MARS + Residual LightGBM`, *adaptive spline deep learning* `ST-KAN`, hingga kalibrasi interval *Adaptive Conformal Prediction (ACP)* dan sintesis akhir.
* ***Pedagogical & Self-Contained*:** Setiap `.ipynb` memuat alasan mengapa metode tersebut dipakai, asumsi/keterbatasannya, persamaan intinya, algoritma kerjanya, serta interpretasi hasil.
* **Anti-*Data Leakage* Ketat:** Seluruh variabel prediktor untuk meramalkan curah hujan $y_{i,t}$ dibatasi secara ketat pada informasi waktu $\le t - 1$. Ambang batas kejadian ekstrem ($P_{15}$ kering & $P_{85}$ basah), standarisasi fitur, serta penalaan *hyperparameter* hanya menggunakan data `train` (dan `val` untuk *tuning*), tanpa menyentuh `test` (`2023–2025`).
* **Interoperabilitas R & Python Melalui Kontrak File Seragam:** Notebook R (`IRkernel`) dan Python bertukar data fitur, prediksi, dan metrik menggunakan skema CSV yang baku dan seragam.

---

## 2. Kontrak Data & Skema Output Seragam (*Data & Output Contract*)

### 2.1 Data Sumber Utama (Terverifikasi)
* **Berkas sumber:** `data/processed/rainfall_jawa_grid_2000_2025.csv`
* **Dimensi:** `13.728` baris (`44` grid $\times$ `312` bulan, Jan 2000 – Des 2025), `22` kolom, `0,0%` *missing value*.
* **Daftar 22 kolom aktual:**  
  `grid_id, grid_row, grid_col, wilayah, subregion, lat, lon, elevation_m, date, year, month, days_in_month, split, PRECTOTCORR, precip_mm_month, T2M, RH2M, PS, WS10M, WD10M, nino34, dmi`
* **Target utama:** `y = precip_mm_month` (`mm/bulan`, non-negatif).

### 2.2 Pembagian Data Kronologis Terkunci (*Locked Chronological Split*)
| Split | Periode | Jumlah Baris Mentah | Baris Efektif (setelah lag 12 bln) | Peran Ilmiah dalam Pipeline |
|---|---|---:|---:|---|
| **`train`** | Jan 2000 – Des 2019 | `10.560` | `10.032` *(2001–2019)* | Pelatihan seluruh model, estimasi klimatologi, dan ambang $P_{15}/P_{85}$ per grid. |
| **`val`** | Jan 2020 – Des 2022 | `1.584` | `1.584` | *Hyperparameter tuning*, seleksi bobot $W$ / transformasi target, dan kalibrasi awal **ACP** (*triple-dip La Niña*). |
| **`test`** | Jan 2023 – Des 2025 | `1.584` | `1.584` | Evaluasi akhir terkunci (*unseen*), menguji ketahanan model saat **El Niño kuat 2023/2024**. |

### 2.3 Berkas Fitur Bersama & Artefak Spasial (Output `NB 00`)
Seluruh model mulai dari `NB 01` hingga `NB 07` membaca fitur dari berkas tunggal hasil `NB 00`:

1. **`data/processed/dataset_st_features.csv`** (semua fitur prediktor wajib pada waktu $\le t - 1$):
   * **Identitas & Target:** `grid_id, grid_row, grid_col, wilayah, subregion, date, year, month, split, precip_mm_month`
   * **Temporal Lag:** `y_lag1`, `y_lag2`, `y_lag3`, `y_lag12`, `y_roll3_mean`, `y_roll3_std`
   * **Spatial-Temporal Lag ($S_{i,t-k} = \sum_{j \neq i} w_{ij} y_{j,t-k}$):** `S_queen_lag1`, `S_queen_lag2`, `S_knn4_lag1`, `S_idw_lag1`
   * **Meteorologi Lokal ($t - 1$):** `T2M_lag1`, `RH2M_lag1`, `PS_lag1`, `WS10M_lag1`, `u_wind_lag1`, `v_wind_lag1`
   * **Indeks Iklim Global (Lag 1–3):** `nino34_lag1`, `nino34_lag2`, `nino34_lag3`, `dmi_lag1`, `dmi_lag2`, `dmi_lag3`
   * **Spasial Statis & Siklikal:** `lat`, `lon`, `elevation_m`, `sin_m`, `cos_m`
2. **`data/processed/train_quantiles_per_grid.csv`**:  
   Kolom: `grid_id, p15_train, p85_train, mean_train, sd_train` (dihitung eksklusif dari `split == "train"` untuk evaluasi deteksi ekstrem kering/basah tanpa *leakage*).
3. **Matriks Bobot Spasial (*row-standardized* $44 \times 44$):**  
   `data/processed/W_queen.csv`, `data/processed/W_knn4.csv`, `data/processed/W_idw.csv`.

### 2.4 Skema Output Prediksi Seragam (`results/predictions/pred_<model>.csv`)
Setiap notebook pemodelan (`NB 01`–`NB 06`) wajib mengekspor prediksi untuk **`train`, `val`, dan `test`** dalam skala asli `mm/bulan` (dengan *clipping* $\hat{y} \ge 0$):
* **Kolom wajib:** `grid_id, date, year, month, subregion, split, y_true, y_pred, residual, model_name`
* **Catatan desain:** Baris `train` ikut diekspor karena diperlukan oleh: (a) pelatihan tahap ke-2 model **Hybrid (`NB 05`)** pada residual `ST-MARS`, dan (b) perhitungan diagnostik **Residual Moran's I** di setiap split.

### 2.5 Skema Output Metrik Seragam (`results/tables/metrics_<model>.csv`)
Setiap model mengekspor ringkasan metrik per split (`train`, `val`, `test`):
* **Kolom wajib:** `model_name, split, rmse, mae, r2, skill_score, recall_dry_p15, f1_dry_p15, recall_wet_p85, f1_wet_p85, resid_morans_i, resid_morans_p`

---

## 3. Peta Jalan 8 Notebook Bertahap (`notebooks/00` s.d. `07`)

### 3.1 Ringkasan Urutan Eksekusi (Dari Paling Sederhana ke Mutakhir)
| Urutan | Nama File Notebook | Kernel | Fokus Model / Tugas | Output Utama | Estimasi Run |
|---|---|---|---|---|---|
| **00** | `00_data_prep_and_st_features.ipynb` | Python | Matriks $W$, Moran's I, & *feature engineering* $\le t-1$ | `dataset_st_features.csv`, `W_*.csv`, `train_quantiles_per_grid.csv` | ~5 detik |
| **01** | `01_baseline_climatology_ols_ar.ipynb` | Python | Klimatologi Bulanan, *Seasonal Naive*, & `ST-Ridge` | `pred_climatology.csv`, `pred_snaive.csv`, `pred_st_ridge.csv` | ~5 detik |
| **02** | `02_ablation_st_mars.ipynb` | R (`IRkernel`) | *Ablation* (`MARS-T` $\rightarrow$ `ST-MARS`), *tuning*, & bedah *knot* | `pred_mars_*.csv`, `pred_st_mars.csv`, tabel `evimp` & *knot* | ~1–2 menit |
| **03** | `03_setar_tree_and_forest.ipynb` | R (`IRkernel`) | `SETAR-Tree` & `SETAR-Forest` (2023) | `pred_setar_tree.csv`, `pred_setar_forest.csv` | ~2–5 menit |
| **04** | `04_lightgbm_and_shap.ipynb` | Python | `LightGBM` (*Val-tuned*) + interpretabilitas `TreeSHAP` | `pred_lightgbm.csv`, grafik & tabel ranking `SHAP` | ~15–30 detik |
| **05** | `05_hybrid_st_mars_residual_lgbm.ipynb` | Python | **Hybrid `ST-MARS + Residual LightGBM`** | `pred_hybrid_st_mars_lgbm.csv`, perbandingan Residual Moran's I | ~15–30 detik |
| **06** | `06_st_kan_pytorch.ipynb` | Python | **`ST-KAN`** (*learnable B-splines*, PyTorch) | `pred_st_kan.csv`, kurva B-spline fitur kunci | ~2–4 menit (CPU) |
| **07** | `07_conformal_acp_and_final_evaluation.ipynb` | Python | **Split Conformal vs ACP (90%)**, DM Test, El Niño, & Peta | Tabel final 2 lapisan (`metrics_all_final.csv`), peta 44 grid | ~15 detik |

---

### 3.2 Spesifikasi Rinci Per Notebook

#### Notebook `00_data_prep_and_st_features.ipynb` (Python — Fondasi & Anti-Leakage)
* **Teori & Algoritma:** Definisi panel spasio-temporal $y_{i,t}$, konstruksi tiga matriks ketetanggaan ruang ($W_{\text{Queen}}$, $W_{\text{kNN4}}$, $W_{\text{IDW}}$) beserta *row-standardization* ($\sum_j w_{ij} = 1$), uji autokorelasi spasial **Global Moran's I** dengan uji permutasi Monte Carlo, transformasi arah–kecepatan angin $(WS, WD) \rightarrow (u, v)$, dan penyusunan lag temporal + *spatial-temporal lag* secara kronologis per `grid_id`.
* **Validasi Otomatis:** *Assertion* bahwa tidak ada `NaN` setelah membuang 12 bulan pertama tahun 2000, dan *assertion* tidak ada informasi $t$ yang bocor ke prediktor.

#### Notebook `01_baseline_climatology_ols_ar.ipynb` (Python — Model Paling Sederhana)
* **Model yang Dibangun:**
  1. **Klimatologi Bulanan per Grid (`Climatology`):** $\hat{y}_{i,m} = \bar{y}_{i,m}^{\text{train}}$ — menjadi acuan nol ($\text{SS} = 0$) bagi **Skill Score** seluruh model berikutnya.
  2. ***Seasonal Naive* (`SNaive`):** $\hat{y}_{i,t} = y_{i,t-12}$ — *benchmark* naif musiman.
  3. **Regresi Linear / *Ridge* Spasio-Temporal (`ST-Ridge`):** $\hat{y}_{i,t} = \beta_0 + \mathbf{x}_{i,t-1}^\top \boldsymbol{\beta}$ dengan penalti $L_2$ ($\lambda$ dipilih via `val`).
* **Teori & Diagnostik:** *Closed-form OLS / Ridge*, makna *Skill Score*, serta uji **non-linearitas / autokorelasi residual** (plot residual vs `nino34` dan Residual Moran's I) untuk membuktikan secara empiris mengapa model linear global belum cukup dan memotivasi penggunaan `ST-MARS`.

#### Notebook `02_ablation_st_mars.ipynb` (R `IRkernel` — Paket `earth` & `spdep`)
* **Teori & Algoritma:** *Multivariate Adaptive Regression Splines* (Friedman, 1991) dan perluasan spasio-temporal **ST-MARS** (Xu dkk., 2013): fungsi basis *hinge* $(x - c)_+ = \max(0, x - c)$ dan $(c - x)_+$, algoritma **Forward Pass** (penambahan pasangan fungsi basis + interaksi) dan **Backward Pruning** via *Generalized Cross-Validation* (`GCV`), serta metrik kepentingan fitur `evimp` (`nsubsets`, `gcv`, `rss`).
* **Eksperimen Wajib:**
  1. **Ablation Study Berjenjang (RQ1):** `MARS-T` (lag temporal + siklikal) $\rightarrow$ `MARS-TM` (+ meteorologi lokal $t-1$) $\rightarrow$ `MARS-TMC` (+ `nino34` & `dmi` lag 1–3) $\rightarrow$ **`ST-MARS`** (+ *spatial lag* & `lat`/`lon`/`elevation_m`).
  2. **Tuning di `val`:** `degree` $\in \{1, 2\}$, skema $W$ (`Queen`, `kNN4`, `IDW`), *grid* `nprune`, serta uji sensitivitas skala target asli vs $\sqrt{y}$ / $\log(1+y)$ (dievaluasi ulang pada skala mm asli).
  3. **Bedah Interpretabilitas (RQ4):** Ekstraksi persamaan *hinge*, nilai ambang batas (*knot*) pada `nino34`, `dmi`, `RH2M`, dan interaksi spasial.

#### Notebook `03_setar_tree_and_forest.ipynb` (R `IRkernel` — Paket `setartree`)
* **Teori & Algoritma:** *Self-Exciting Threshold Autoregressive Tree* (**SETAR-Tree**) dan ***SETAR-Forest*** (Godahewa dkk., 2023). Menjelaskan bagaimana SETAR-Tree mempartisi deret waktu global menjadi sub-rezim linear menggunakan uji signifikansi F (*linearity test*) sebagai kriteria pemecahan cabang (*splitting*), beserta kontras konseptualnya terhadap *hinge* kontinu pada `ST-MARS`.
* **Eksperimen Wajib:** Melatih model global lintas 44 grid (`SETAR-Tree` dan `SETAR-Forest`) pada himpunan fitur yang sama agar perbandingan adil, melakukan *tuning* kedalaman/ambang signifikansi pada `val`, dan mengekspor prediksi ke CSV standar.

#### Notebook `04_lightgbm_and_shap.ipynb` (Python — `lightgbm` & `shap`)
* **Teori & Algoritma:** *Gradient Boosted Decision Trees* berbasis histogram + *Leaf-wise Tree Growth* (`LightGBM`) serta teori nilai permainan kooperatif **Shapley Values (`TreeSHAP`)** (Lundberg & Lee, 2017) untuk dekomposisi kontribusi fitur lokal maupun global ($\hat{y} = \phi_0 + \sum_j \phi_j$).
* **Eksperimen Wajib:** *Tuning* hiperparameter (`num_leaves`, `learning_rate`, `min_child_samples`, `early_stopping` di `val`), perhitungan `TreeSHAP` pada `test`, *summary plot*, dan *dependence plot* untuk `nino34_lag1`, `dmi_lag1`, dan `S_queen_lag1` untuk dibandingkan dengan *knot* `ST-MARS` (RQ4).

#### Notebook `05_hybrid_st_mars_residual_lgbm.ipynb` (Python — Inovasi Model Utama 1)
* **Teori & Algoritma:** Dekomposisi dua tahap (*Residual Boosting Hybrid*):
  $$\hat{y}_{i,t}^{\text{Hybrid}} = \max\!\left(0,\; \hat{y}_{i,t}^{\text{ST-MARS}} + \hat{e}_{i,t}^{\text{LGBM}}\right), \qquad e_{i,t} = y_{i,t} - \hat{y}_{i,t}^{\text{ST-MARS}}$$
  `ST-MARS` bertindak sebagai kerangka *interpretable* penangkap tren musiman, efek ENSO/IOD, dan *spatial lag* global, sedangkan `LightGBM` dangkal ter-regularisasi (*low `max_depth`, high `min_child_samples`*) dilatih khusus pada residual `train` untuk menangkap heterogenitas lokal antar-grid yang tidak tertangkap oleh parameter global `ST-MARS`.
* **Diagnostik Kunci:** Mengecek penurunan **Residual Moran's I** dari `ST-MARS` ke `Hybrid` untuk membuktikan berkurangnya sisa pola spasial yang belum terjelaskan.

#### Notebook `06_st_kan_pytorch.ipynb` (Python — Pembanding *Deep Learning* Modern 2024–2025)
* **Teori & Algoritma:** *Teorema Representasi Kolmogorov–Arnold* dan arsitektur **Kolmogorov–Arnold Network (`ST-KAN`)**: mengganti bobot skalar linear + aktivasi tetap pada MLP menjadi fungsi univariat **B-spline yang dapat dipelajari** (*learnable B-splines*) di setiap koneksi (*edge*) menggunakan **rekursi Cox–de Boor** (diimplementasikan secara bersih dalam PyTorch murni tanpa ketergantungan *library* eksternal yang rapuh).
* **Posisi dalam Narasi Ilmiah:** Menjadi pembanding langsung evolusi *adaptive splines* modern (2024–2025) melawan *hinge splines* klasik pada `ST-MARS` (1991/2013) dengan input `dataset_st_features.csv` yang identik. Termasuk *early stopping* di `val`, visualisasi kurva B-spline terpelajari untuk fitur iklim & spasial kunci, serta evaluasi akurasi di `test`.

#### Notebook `07_conformal_acp_and_final_evaluation.ipynb` (Python — Inovasi Utama 2 & Sintesis Akhir)
* **Teori & Algoritma:**
  1. ***Split Conformal Prediction*** (interval konstan berbasis kuantil residual `val`, untuk menunjukkan keterbatasan asumsi *exchangeability* saat rezim bergeser).
  2. ***Adaptive Conformal Prediction (ACP)* (Zaffran dkk., 2022):** Pembaruan tingkat signifikansi dinamis $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \text{err}_t)$ di sepanjang horizon uji bulanan agar cakupan empiris tetap terjaga di sekitar target $1 - \alpha = 90\%$ melewati transisi *La Niña* (`val`) ke *El Niño* (`test`).
* **Evaluasi & Sintesis Final (Menjawab RQ1–RQ4):**
  * **Lapisan 1 (Akurasi Titik):** Tabel gabungan semua model (`RMSE`, `MAE`, $R^2$, *Skill Score*, deteksi ekstrem $< P_{15}$ & $> P_{85}$ via Recall/F1), **Uji Diebold–Mariano** berpasangan terhadap `ST-MARS`, dan **Residual Moran's I**.
  * **Lapisan 2 (Kualitas Interval 90%):** `PICP` (*Prediction Interval Coverage Probability*), `MPIW` (*Mean Prediction Interval Width*), dan *Winkler Score* untuk **Split Conformal vs ACP** pada seluruh model (dengan fokus utama **Conformalized ST-MARS**).
  * **Bedah Kasus & Spasial:** Performa khusus periode **El Niño 2023/2024**, peta spasial RMSE & *coverage* 44 grid Pulau Jawa, serta sintesis konsistensi *knot* `ST-MARS` vs `SHAP` vs B-spline `ST-KAN`.

---

## 4. Standar Struktur Internal Setiap Notebook (*8-Section Blueprint*)

Agar seragam dan mudah diikuti saat *running* mandiri, **setiap file `.ipynb` (00–07)** wajib mengikuti kerangka 8 bagian berikut:

1. **Bagian 1 — Judul, Tujuan, & Posisi di Pipeline:** Penjelasan singkat peran notebook ini, *input* yang dibutuhkan, *output* yang dihasilkan, dan kaitannya dengan Rumusan Masalah (RQ1–RQ4).
2. **Bagian 2 — Landasan Teori & Formulasi Matematis:** Penjelasan konseptual metode dalam bahasa Indonesia akademis yang jernih, persamaan LaTeX lengkap, serta asumsi/kelebihan/keterbatasan metode.
3. **Bagian 3 — Algoritma & *Pseudocode* Langkah-demi-Langkah:** Rangkaian logika algoritmik yang memetakan teori ke kode.
4. **Bagian 4 — Setup Lingkungan & Pemeriksaan Paket:** Impor pustaka, penetapan *random seed* deterministik (`42`), konfigurasi *path* relatif proyek, serta pengecekan versi paket.
5. **Bagian 5 — Muat Data & Validasi Anti-*Leakage*:** Membaca `dataset_st_features.csv` (dan prediksi tahap sebelumnya bila perlu), memeriksa jumlah baris per `split` (`train/val/test`), serta verifikasi tipe data.
6. **Bagian 6 — Pelatihan Model & Penalaan (*Tuning*) di `Val`:** Implementasi terstruktur dengan komentar kode yang jelas; pemilihan hiperparameter hanya memakai `val`.
7. **Bagian 7 — Evaluasi, Diagnostik, & Visualisasi:** Menghitung seluruh metrik standar pada `train`, `val`, `test`, Residual Moran's I, serta grafik diagnostik/interpretabilitas (tersimpan ke `results/figures/`).
8. **Bagian 8 — Ekspor Artefak & Panduan Membaca Output:** Menulis `pred_<model>.csv` dan `metrics_<model>.csv` sesuai kontrak Bab 2, disertai sel Markdown ringkas berisi poin penting yang harus diperhatikan dari hasil eksekusi.

---

## 5. Kesiapan Lingkungan Lokal & Mitigasi Risiko

Berdasarkan audit langsung terhadap lingkungan komputasi lokal saat ini:

| Komponen Lingkungan | Status Terverifikasi Saat Ini | Kebutuhan Tambahan / Catatan Mitigasi |
|---|---|---|
| **Python (`3.15.0` & `3.14.3`)** | **Terpasang:** `numpy`, `pandas`, `scipy`, `scikit-learn`, `statsmodels`, `matplotlib`, `jupyter`, `ipykernel`. | **`NB 00` dan `NB 01` langsung siap dijalankan sekarang** tanpa instalasi tambahan apa pun. |
| **Paket Python untuk NB 04–06** | **Belum terpasang:** `lightgbm`, `shap`, `torch`, `seaborn`, `nbformat`. | Python `3.15.0` sangat baru sehingga *prebuilt wheel* untuk `torch`/`shap`/`lightgbm` mungkin belum tersedia di PyPI untuk 3.15. **Mitigasi:** (a) instal di Python `3.14` atau buat *virtual environment* **Python `3.12`/`3.13`** khusus `NB 04–06`, atau (b) jalankan `NB 04–06` di **Google Colab** dengan mengunggah `dataset_st_features.csv` dan `pred_st_mars.csv` yang ukurannya ringan (< 5 MB). |
| **R (`R-4.6.0` & `R-4.5.2`)** | **Terpasang:** `IRkernel`, `forecast`. **Belum terpasang:** `earth`, `setartree`, `spdep`, `tseries`. | Sebelum menjalankan `NB 02` & `NB 03`, jalankan satu kali di R Console / sel setup: `install.packages(c("earth", "setartree", "spdep", "tseries"))`. Jika kompilasi paket dari sumber butuh *compiler* di Windows, pastikan **Rtools46** (atau gunakan R 4.5 + Rtools45) tersedia agar instalasi biner/CRAN berjalan mulus. |
| **Kapasitas Data & Waktu Run** | `13.728` baris total (44 grid $\times$ 312 bulan). | Semua 8 notebook dirancang agar dapat selesai dijalankan di **CPU laptop standar** dalam hitungan detik hingga maksimal ~5 menit per notebook. |

---

## 6. Struktur Direktori Target & Kriteria Penerimaan (*Definition of Done*)

### 6.1 Pohon Folder Proyek
```text
FP/
├── PRD_Notebook_Pipeline_FP_Jawa.md
├── data/
│   └── processed/
│       ├── rainfall_jawa_grid_2000_2025.csv         # (Sudah ada)
│       ├── dataset_st_features.csv                  # (Output NB 00)
│       ├── train_quantiles_per_grid.csv             # (Output NB 00)
│       ├── W_queen.csv / W_knn4.csv / W_idw.csv     # (Output NB 00)
├── notebooks/
│   ├── 00_data_prep_and_st_features.ipynb
│   ├── 01_baseline_climatology_ols_ar.ipynb
│   ├── 02_ablation_st_mars.ipynb
│   ├── 03_setar_tree_and_forest.ipynb
│   ├── 04_lightgbm_and_shap.ipynb
│   ├── 05_hybrid_st_mars_residual_lgbm.ipynb
│   ├── 06_st_kan_pytorch.ipynb
│   └── 07_conformal_acp_and_final_evaluation.ipynb
└── results/
    ├── predictions/                                 # pred_<model>.csv (train/val/test)
    ├── tables/                                      # metrics_<model>.csv & ringkasan final
    └── figures/                                     # Grafik diagnostik, knot, SHAP, B-spline, peta
```

### 6.2 Kriteria Penerimaan (*Definition of Done* per Notebook)
Sebuah notebook dinyatakan selesai apabila memenuhi seluruh syarat berikut:
1. Berisi lengkap 8 bagian standar (termasuk teori, persamaan LaTeX, algoritma, kode, dan panduan baca output).
2. Dapat dijalankan oleh pengguna dari awal hingga akhir (*Run All*) tanpa *error* sintaks maupun kebocoran data (`train`/`val`/`test` terverifikasi).
3. Menghasilkan berkas prediksi dan metrik sesuai skema kontrak Bab 2.4 dan 2.5.
4. Angka metrik di layar (*output cell*) konsisten dengan berkas CSV yang diekspor.

### 6.3 Alur Kerja Kolaboratif (*Step-by-Step Delivery*)
1. **Penyusunan:** Asisten menyusun **satu `.ipynb`** secara tuntas sesuai PRD ini.
2. **Eksekusi Mandiri:** Pengguna menjalankan notebook tersebut di Jupyter/VS Code lokal (atau Colab bila perlu).
3. **Verifikasi & Diskusi:** Pengguna membagikan hasil/angka kunci atau kendala (jika ada) untuk dibedah interpretasinya sebelum berlanjut ke notebook berikutnya.
