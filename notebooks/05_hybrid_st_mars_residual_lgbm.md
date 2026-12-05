# NB 05: Hybrid ST-MARS + Residual LightGBM

Pendamping `05_hybrid_st_mars_residual_lgbm.ipynb`.

## 1. Tujuan dan posisi di pipeline

NB 05 menguji inovasi pertama: apakah LightGBM dangkal yang mempelajari residual ST-MARS dapat menangkap pola yang terlewat oleh ST-MARS, terutama pola spasial galat (Residual Moran's I), tanpa membuang kerangka ST-MARS yang dapat ditafsirkan (RQ2).

| | Berkas |
|---|---|
| Masukan | `data_fitur/dataset_st_features.csv`, `results/predictions/pred_st_mars.csv` (NB 02) |
| Keluaran | `results/predictions/pred_hybrid_st_mars_lgbm.csv`, `results/tables/metrics_hybrid_st_mars_lgbm.csv` |
| Tabel pendukung | `results/tables/tuning_hybrid.csv` |
| Gambar | `results/figures/nb05_delta_rmse_grid.png` |

## 2. Landasan teori dan formulasi

### 2.1 Dekomposisi dua tahap

$$e_{i,t} = y_{i,t} - \hat{y}^{\text{ST-MARS}}_{i,t}, \qquad \hat{y}^{\text{Hybrid}}_{i,t} = \max\!\left(0,\; \hat{y}^{\text{ST-MARS}}_{i,t} + \hat{e}^{\text{LGBM}}_{i,t}\right).$$

ST-MARS menangkap musim, respons ENSO, dan persistensi dengan knot yang dapat dibaca. LightGBM tahap kedua dilatih untuk meramalkan $e_{i,t}$ dari 28 prediktor NB 00 ditambah $\hat{y}^{\text{ST-MARS}}_{i,t}$ sendiri. Prediksi ST-MARS dimasukkan agar koreksi dapat bergantung pada besar ramalan, misalnya bila ST-MARS sistematis terlalu rendah untuk bulan sangat basah.

### 2.2 Regularisasi

LightGBM dibuat dangkal supaya tidak mempelajari ulang seluruh sinyal:

- `max_depth` ∈ {1, 2, 3}, artinya paling banyak 8 daun.
- `min_child_samples` ∈ {100, 300, 1000}.
- `learning_rate` ∈ {0,03; 0,1}.
- Nilai tetap: `reg_lambda` 1, `subsample` dan `colsample_bytree` 0,8.
- *Early stopping* 100 pohon pada RMSE residual val.

Grid berisi 18 kombinasi. Konfigurasi dipilih berdasarkan RMSE val prediksi Hybrid dalam mm.

### 2.3 Asumsi dan keterbatasan

- Residual train adalah residual *in-sample* ST-MARS, sehingga lebih kecil dan lebih "bersih" daripada residual val atau test. Tahap kedua belajar dari galat yang sedikit lebih kecil dari kenyataan. PRD meminta pelatihan di residual train, dan regularisasi kuat dipakai untuk mengimbanginya.
- Kalau ST-MARS bias di val (rata-rata residual val +27 mm, karena La Niña lebih basah), tahap kedua tidak dapat melihat bias itu dari train.

## 3. Algoritma

1. Muat fitur dan `pred_st_mars.csv`, lalu pastikan baris keduanya sejajar (grid, tanggal, y).
2. Bentuk $e_{i,t}$ dan fitur tambahan `yhat_st_mars`.
3. Untuk 18 kombinasi: latih LightGBM di residual train dengan *early stopping* di residual val, lalu hitung RMSE val Hybrid (mm).
4. Latih ulang konfigurasi terbaik, pastikan RMSE val sama, lalu bentuk prediksi Hybrid untuk semua split.
5. Hitung metrik PRD §2.5, porsi *gain* fitur, dan perubahan RMSE test per grid.

## 8. Panduan membaca output

### Konfigurasi terpilih

`max_depth` 3, `min_child_samples` 300, `learning_rate` 0,1, dan 80 pohon. RMSE val turun dari 105,47 (ST-MARS) ke 104,02.

### Metrik

| Model | RMSE val | RMSE test | SS test | F1 kering test | F1 basah test | Residual I test |
|---|---:|---:|---:|---:|---:|---:|
| ST-MARS | 105,5 | 97,1 | 0,213 | 0,289 | 0,543 | 0,627 |
| Hybrid | 104,0 | 97,8 | 0,202 | 0,521 | 0,552 | 0,619 |
| ST-Ridge | 103,6 | 97,8 | 0,202 | 0,242 | 0,530 | 0,636 |

Hal-hal yang perlu diperhatikan:

1. Hybrid membaik di val (−1,5 mm), tetapi sedikit memburuk di test (+0,7 mm). Perbaikan rata-rata tidak terbawa ke periode El Niño 2023/2024.
2. Deteksi bulan kering naik besar: F1 kering test dari 0,289 ke 0,521, dan recall dari 0,187 ke 0,373. Koreksi residual menurunkan prediksi pada bulan yang memang kering.
3. Residual Moran's I turun tipis, dari 0,627 ke 0,619 di test (dan 0,563 ke 0,559 di val). Tahap residual tidak menghilangkan pola spasial galat.

### Fitur yang dipakai tahap kedua

Porsi *gain* teratas: `dmi_lag1` 0,169; `nino34_lag1` 0,136; `nino34_lag3` 0,124; `dmi_lag3` 0,122; `nino34_lag2` 0,086; `dmi_lag2` 0,082. Indeks iklim menyumbang sekitar 72% *gain*, sedangkan `yhat_st_mars` hanya 0,051.

Temuan ini berbeda dari hipotesis PRD. Tahap residual tidak menangkap heterogenitas lokal antargrid. Ia mengoreksi respons terhadap ENSO dan IOD yang di ST-MARS dibatasi oleh `endspan` 528 (DMI tidak terpilih di ST-MARS). Karena indeks iklim bernilai sama untuk semua grid, koreksinya pun hampir seragam secara spasial, dan karena itu Residual Moran's I hampir tidak berubah.

### Peta perubahan RMSE per grid

`nb05_delta_rmse_grid.png` menampilkan RMSE Hybrid dikurangi RMSE ST-MARS di test untuk setiap grid. Biru berarti Hybrid lebih baik. Hanya 13 dari 44 grid yang membaik, dengan median perubahan +1,2 mm. Polanya mengelompok. Grid yang membaik berada di Jawa Timur bagian timur (bujur 112 sampai 114) dan di dataran tinggi Jawa Barat bagian selatan (sekitar 107°BT, 7,5°LS), dengan perbaikan terbesar sekitar −6 mm. Grid yang memburuk berada di pantai utara Jawa Barat (lintang −6 sampai −6,5) dan sebagian Jawa Tengah bagian utara, sampai +6 mm. Dugaan yang perlu diuji lebih lanjut: koreksi berbasis ENSO dan IOD yang hampir seragam cocok untuk wilayah selatan dan timur, tetapi terlalu besar untuk pantai utara. Pola ini mendukung gagasan bahwa respons iklim berbeda antarwilayah, sesuatu yang belum dapat ditangkap oleh model global mana pun dalam pipeline ini.
