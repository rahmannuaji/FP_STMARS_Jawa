# NB 01: Baseline klimatologi, Seasonal Naive, dan ST-Ridge

Pendamping `01_baseline_climatology_ols_ar.ipynb`. Rumus metrik yang dipakai semua notebook Python ada di `notebooks/metrik.py` dan dijelaskan di bagian 2.4 berkas ini.

## 1. Tujuan dan posisi di pipeline

NB 01 membangun tiga model paling sederhana sebagai batas bawah. Model yang lebih rumit (ST-MARS, SETAR, LightGBM, Hybrid, ST-KAN) baru layak dipakai bila mengalahkan ketiganya di `test`.

| | Berkas |
|---|---|
| Masukan | `data_fitur/dataset_st_features.csv`, `data_fitur/train_quantiles_per_grid.csv`, `data_fitur/W_queen.csv` |
| Keluaran | `results/predictions/pred_climatology.csv`, `pred_snaive.csv`, `pred_st_ridge.csv`; `results/tables/metrics_climatology.csv`, `metrics_snaive.csv`, `metrics_st_ridge.csv` |
| Gambar | `results/figures/nb01_ridge_tuning.png`, `nb01_ridge_residual_nonlinear.png` |

Klimatologi menjadi acuan nol Skill Score bagi semua model. ST-Ridge menjadi pembanding linear langsung bagi ST-MARS pada RQ1: kalau ST-MARS tidak lebih baik dari ST-Ridge dengan fitur yang sama, fungsi *hinge* tidak memberi tambahan apa pun.

## 2. Landasan teori dan formulasi

### 2.1 Klimatologi bulanan per grid

$$\hat{y}_{i,t} = \bar{y}^{\text{train}}_{i,m(t)} = \frac{1}{|T_m|} \sum_{s \in T_m} y_{i,s},$$

dengan $T_m$ himpunan bulan $m$ di periode train 2000 sampai 2019. Model ini hanya mengetahui musim dan lokasi. Ia tidak pernah meramalkan bulan yang lebih kering dari rata-rata, sehingga recall kering P15-nya hampir pasti nol.

### 2.2 Seasonal Naive

$$\hat{y}_{i,t} = y_{i,t-12}.$$

Ramalan bulan ini sama dengan bulan yang sama tahun lalu. Model ini menangkap musim, tetapi ikut membawa seluruh anomali tahun lalu.

### 2.3 ST-Ridge

$$\hat{y}_{i,t} = \beta_0 + \mathbf{x}_{i,t-1}^\top \boldsymbol{\beta}, \qquad \hat{\boldsymbol{\beta}} = \arg\min_{\boldsymbol{\beta}} \sum_{i,t} \left(y_{i,t} - \beta_0 - \mathbf{x}_{i,t-1}^\top \boldsymbol{\beta}\right)^2 + \alpha \lVert \boldsymbol{\beta} \rVert_2^2.$$

Vektor $\mathbf{x}_{i,t-1}$ berisi 28 prediktor dari NB 00, termasuk `clim_train`. Prediktor distandarkan dengan rata-rata dan simpangan baku `train`. Solusi bentuk tertutupnya $\hat{\boldsymbol{\beta}} = (X^\top X + \alpha I)^{-1} X^\top y$; untuk $\alpha = 0$ hasilnya sama dengan OLS. Penalti $L_2$ menstabilkan koefisien ketika prediktor saling berkorelasi, misalnya tiga versi spatial lag dan tiga lag Niño 3.4 (Hoerl dan Kennard, 1970).

Nilai $\alpha$ dipilih dari 25 titik log antara $10^{-2}$ dan $10^{4}$ berdasarkan RMSE `val`, bersama pilihan target: curah hujan asli (`raw`) atau anomali terhadap klimatologi train ($y_{i,t} - \bar{y}^{\text{train}}_{i,m}$, `anom`). Target anomali dikembalikan ke mm dengan menambahkan klimatologi sebelum dievaluasi. Pilihan target yang sama dipakai di NB 02 agar ST-Ridge dan ST-MARS dibandingkan secara adil. Model final dilatih ulang di `train` saja. Dengan cara ini residual `val` tetap *out-of-sample*, dan NB 07 membutuhkannya untuk kalibrasi interval ACP.

### 2.4 Metrik seragam (`metrik.py`)

Semua metrik dihitung terpisah untuk `train`, `val`, dan `test` pada skala mm/bulan, setelah prediksi dipotong $\hat{y} \ge 0$.

$$\text{RMSE} = \sqrt{\tfrac{1}{N}\textstyle\sum (y - \hat{y})^2}, \qquad \text{MAE} = \tfrac{1}{N}\textstyle\sum |y - \hat{y}|, \qquad R^2 = 1 - \frac{\text{MSE}}{\text{Var}(y)}.$$

$$\text{SS} = 1 - \frac{\text{MSE}_{\text{model}}}{\text{MSE}_{\text{klimatologi}}}.$$

SS > 0 berarti model lebih baik dari klimatologi pada split yang sama.

Deteksi ekstrem memakai ambang per grid dari `train_quantiles_per_grid.csv`. Bulan kering sebenarnya adalah $y_{i,t} < P_{15,i}$, dan model dianggap mendeteksinya bila $\hat{y}_{i,t} < P_{15,i}$. Bulan basah memakai $P_{85,i}$ dengan arah sebaliknya. Recall adalah porsi kejadian sebenarnya yang tertangkap. F1 adalah rata-rata harmonik antara recall dan presisi.

Residual Moran's I dihitung dengan $W_{\text{Queen}}$. Untuk setiap bulan, Moran's I dari 44 residual dihitung, lalu dirata-ratakan sepanjang split. Nilai $p$ berasal dari 999 permutasi label grid. Setiap permutasi menerapkan pengacakan yang sama ke semua bulan, sehingga struktur waktu tetap utuh dan yang diacak hanya posisi sel. Nilai $p$ terkecil yang mungkin adalah 0,001. Residual Moran's I yang tinggi berarti galat model masih mengelompok di ruang: sel bertetangga cenderung sama-sama terlalu tinggi atau sama-sama terlalu rendah.

### 2.5 Asumsi dan keterbatasan

- ST-Ridge mengasumsikan hubungan linear dan aditif. Efek ambang, misalnya Niño 3.4 baru berpengaruh setelah melewati nilai tertentu, tidak dapat ditangkap.
- Satu set koefisien berlaku untuk 44 grid sekaligus. Perbedaan antarlokasi hanya masuk lewat `lat`, `lon`, dan `elevation_m` sebagai geseran intersep.
- Seasonal Naive dan Klimatologi tidak dituning, sehingga `val` tidak dipakai untuk keduanya.

## 3. Algoritma

1. Muat `dataset_st_features.csv` dan pastikan jumlah baris per split serta tidak ada NaN.
2. Klimatologi: gabungkan setiap baris dengan rata-rata train grid dan bulan yang sama.
3. Seasonal Naive: pakai kolom `y_lag12` sebagai prediksi.
4. ST-Ridge: untuk setiap pasangan target dan $\alpha$, latih *pipeline* standardisasi dan Ridge di `train`, prediksi `val`, potong ke $\ge 0$, lalu hitung RMSE. Pilih pasangan dengan RMSE `val` terkecil dan latih ulang di `train`.
5. Bentuk tabel prediksi PRD §2.4 untuk ketiga model, lalu hitung metrik PRD §2.5 per split.
6. Pastikan Skill Score klimatologi bernilai 0 di semua split sebagai pemeriksaan rumus.
7. Plot rata-rata residual ST-Ridge per desil `nino34_lag1`, `y_lag1`, dan `RH2M_lag1`.
8. Ekspor CSV, baca ulang, dan pastikan angkanya sama dengan tabel di layar.

## 8. Panduan membaca output

### Tuning ST-Ridge

Konfigurasi terbaik adalah target `raw` dengan $\alpha$ = 0,01, titik terkecil dalam grid, dan RMSE `val` 103,58 mm. Target `anom` menghasilkan RMSE yang sama persis. Hal ini wajar: karena `clim_train` sudah menjadi prediktor, mengurangkannya dari target hanya menggeser koefisiennya sebesar satu, dan model linear tidak berubah. Kurva RMSE `val` datar dari $10^{-2}$ sampai sekitar $10^{1}$ dan baru naik setelah $10^{2}$. Penalti hampir tidak berpengaruh, sehingga ST-Ridge praktis sama dengan OLS. Dengan 10.032 baris train dan 28 prediktor, kolinearitas tidak cukup parah untuk merusak OLS.

### Koefisien terstandar

Sepuluh koefisien terbesar (mm per satu simpangan baku prediktor) dipimpin `elevation_m` (162,8), `PS_lag1` (135,9), `clim_train` (85,3), dan `T2M_lag1` (49,4). Koefisien `elevation_m` dan `PS_lag1` sama-sama besar karena tekanan permukaan turun seiring ketinggian, sehingga keduanya saling mengoreksi. `nino34_lag1` bernilai −41,3: bulan setelah Niño 3.4 tinggi (El Niño) cenderung lebih kering. `S_queen_lag1` bernilai negatif (−26,1) meskipun `y_lag1` positif (23,2). Tanda ini muncul karena spatial lag berkorelasi kuat dengan `y_lag1`, `S_knn4_lag1`, dan `S_idw_lag1`, sehingga koefisien individualnya tidak dapat ditafsirkan sendiri-sendiri.

### Tabel metrik

| Split | Model | RMSE | MAE | $R^2$ | SS | F1 kering | F1 basah | Residual I |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| val | Climatology | 127,3 | 88,7 | 0,327 | 0 | 0,000 | 0,417 | 0,565 |
| val | SNaive | 150,5 | 107,7 | 0,060 | −0,397 | 0,011 | 0,608 | 0,598 |
| val | ST-Ridge | 103,6 | 72,0 | 0,555 | 0,338 | 0,069 | 0,653 | 0,566 |
| test | Climatology | 109,5 | 78,1 | 0,432 | 0 | 0,000 | 0,400 | 0,654 |
| test | SNaive | 143,5 | 106,5 | 0,024 | −0,719 | 0,120 | 0,468 | 0,625 |
| test | ST-Ridge | 97,8 | 71,3 | 0,546 | 0,202 | 0,242 | 0,530 | 0,636 |

Beberapa hal yang perlu diperhatikan:

1. ST-Ridge adalah baseline terkuat. Di `test` RMSE-nya 97,8 mm dengan SS 0,202, artinya MSE-nya 20% lebih kecil dari klimatologi. Angka inilah yang harus dikalahkan ST-MARS.
2. SS ST-Ridge turun dari 0,338 di `val` ke 0,202 di `test`. Periode `val` (La Niña 2020 sampai 2022) lebih jauh dari pola rata-rata, sehingga klimatologi lemah dan model berbasis lag lebih unggul. Periode `test` (El Niño 2023/2024) lebih dekat ke rata-rata.
3. Seasonal Naive kalah dari klimatologi di semua split (SS negatif). Anomali tahun lalu tidak membantu meramalkan bulan yang sama tahun ini.
4. Deteksi bulan kering lemah di semua model: F1 kering ST-Ridge 0,069 di `val` dan 0,242 di `test`. Klimatologi tidak pernah meramalkan di bawah P15, dan ST-Ridge cenderung menarik prediksi ke tengah. Kelemahan ini menjadi salah satu tolok ukur untuk model nonlinear.
5. Residual Moran's I tetap tinggi, 0,57 sampai 0,70 dengan $p = 0{,}001$ di semua split dan model. ST-Ridge hanya menurunkannya sedikit dari klimatologi (0,654 ke 0,636 di `test`). Galat masih mengelompok di ruang, dan inilah motivasi spatial lag nonlinear di ST-MARS serta tahap residual LightGBM di NB 05.

### Residual ST-Ridge per desil

Grafik `nb01_ridge_residual_nonlinear.png` menunjukkan rata-rata residual per desil prediktor untuk `train` dan `test`. Model linear yang memadai akan menghasilkan titik di sekitar garis nol.

- `y_lag1`: di `train` residual negatif pada desil terendah (sekitar −10 mm), positif di tengah (sekitar +13 mm pada 190 mm), lalu negatif lagi di desil tertinggi (sekitar −10 mm). Di `test` lengkungan yang sama jauh lebih besar, dengan puncak sekitar +44 mm pada `y_lag1` 140 mm. Pola U terbalik ini adalah bukti nonlinearitas paling jelas.
- `nino34_lag1`: di `train` residual hampir datar (±12 mm). Di `test` titiknya melompat antara −42 dan +75 mm. Nilai Niño 3.4 di `test` hanya punya sedikit nilai unik per desil, sehingga sebagian lompatan ini berasal dari ukuran sampel kecil, dan bukti nonlinearitas dari variabel ini masih lemah.
- `RH2M_lag1`: residual relatif datar di kedua split, kecuali desil terendah dan tertinggi.

Kesimpulan untuk RQ1: model linear global menyisakan pola nonlinear pada `y_lag1` dan pola spasial pada residual. Keduanya menjadi alasan empiris untuk mencoba ST-MARS di NB 02.

## Rujukan

- Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics, 12*(1), 55–67. https://doi.org/10.2307/1267351
