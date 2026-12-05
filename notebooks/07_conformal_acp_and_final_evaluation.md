# NB 07: Conformal (Split vs ACP 90%) dan evaluasi akhir

Pendamping `07_conformal_acp_and_final_evaluation.ipynb`.

## 1. Tujuan dan posisi di pipeline

NB 07 adalah tahap sintesis. Notebook ini menjawab RQ3 (apakah Conformalized ST-MARS dengan ACP menghasilkan interval 90% yang terkalibrasi melewati pergeseran La Niña ke El Niño) dan menyusun tabel akhir dua lapisan untuk RQ1 sampai RQ4: akurasi titik dan kualitas interval.

| | Berkas |
|---|---|
| Masukan | 12 berkas `results/predictions/pred_<model>.csv` dan `metrics_<model>.csv` dari NB 01 sampai NB 06, `data_mentah/rainfall_jawa_grid_2000_2025.csv` (indeks Niño 3.4), `data_peta/ne_10m_land.geojson` |
| Keluaran | `results/tables/metrics_all_final.csv`, `results/predictions/intervals_conformal_test.csv`, `results/tables/acp_gamma_sensitivity_st_mars.csv` |
| Gambar | `results/figures/nb07_coverage_st_mars.png`, `nb07_peta_rmse_coverage.png` |

## 2. Landasan teori dan formulasi

### 2.1 Split conformal

Skor ketidaksesuaian adalah galat absolut di val, $s_j = |y_j - \hat{y}_j|$ untuk $n = 1.584$ baris val. Interval untuk setiap baris test:

$$\left[\max(0,\; \hat{y}_{i,t} - \hat{q}),\;\; \hat{y}_{i,t} + \hat{q}\right], \qquad \hat{q} = \text{kuantil ke-}\frac{\lceil (n+1)(1-\alpha) \rceil}{n} \text{ dari } \{s_j\}.$$

Bila skor val dan test dapat dipertukarkan (*exchangeable*), cakupan dijamin minimal $1 - \alpha = 90\%$ (Lei dkk., 2018; Angelopoulos dan Bates, 2023). Batas bawah dipotong di nol karena curah hujan tidak negatif. Pemotongan ini tidak mengubah cakupan, karena $y \ge 0$ selalu berada di atas nol.

Kelemahannya, lebar $\hat{q}$ tetap sepanjang test. Bila galat di test lebih kecil atau lebih besar daripada di val (misalnya karena val adalah La Niña yang basah dan test adalah El Niño), interval menjadi terlalu lebar atau terlalu sempit.

### 2.2 Adaptive Conformal Inference (ACP)

ACP memperbarui tingkat signifikansi setiap kali satu bulan baru terungkap (Gibbs dan Candès, 2021; Zaffran dkk., 2022):

$$\alpha_{i,t+1} = \alpha_{i,t} + \gamma\left(\alpha - \text{err}_{i,t}\right), \qquad \text{err}_{i,t} = \mathbb{1}\{y_{i,t} \notin \hat{C}_{i,t}\}.$$

Kalau interval meleset, $\alpha_{i,t}$ turun sehingga interval berikutnya lebih lebar. Kalau tepat, $\alpha_{i,t}$ naik perlahan sehingga interval menyempit. Untuk $\gamma > 0$, rata-rata galat cakupan jangka panjang dijamin mendekati $\alpha$ tanpa asumsi *exchangeability*.

Pilihan implementasi di notebook ini:

- $\alpha_{i,t}$ diperbarui terpisah untuk setiap grid (44 deret), dimulai dari $\alpha = 0{,}1$ di Januari 2023.
- Skor kalibrasi adalah galat absolut val ditambah galat test yang sudah terungkap sampai bulan $t-1$ dari semua grid. Informasi yang dipakai hanya dari masa lalu, sehingga tidak ada *leakage*.
- Lebar interval adalah kuantil ke-$(1 - \alpha_{i,t})$ dari skor tersebut. Bila $\alpha_{i,t} \le 0$, dipakai skor maksimum; secara teori interval semestinya tak hingga.
- $\gamma = 0{,}01$ ditetapkan sebelum melihat hasil test. Sensitivitas terhadap $\gamma \in \{0;\ 0{,}005;\ 0{,}01;\ 0{,}02;\ 0{,}05\}$ dilaporkan hanya untuk ST-MARS. $\gamma = 0$ setara dengan split conformal yang skornya terus diperbarui.


### 2.3 Metrik interval

$$\text{PICP} = \frac{1}{N}\sum \mathbb{1}\{L \le y \le U\}, \qquad \text{MPIW} = \frac{1}{N}\sum (U - L),$$

$$\text{Winkler} = \frac{1}{N}\sum \left[(U - L) + \frac{2}{\alpha}(L - y)\,\mathbb{1}\{y < L\} + \frac{2}{\alpha}(y - U)\,\mathbb{1}\{y > U\}\right].$$

PICP harus mendekati 0,90. MPIW mengukur ketajaman. Skor Winkler menggabungkan keduanya: lebar ditambah penalti 20 kali jarak meleset untuk $\alpha = 0{,}1$, sehingga makin kecil makin baik (Gneiting dan Raftery, 2007).

### 2.4 Uji Diebold-Mariano

Untuk membandingkan akurasi titik setiap model dengan ST-MARS, selisih rugi kuadrat dirata-ratakan per bulan untuk 44 grid:

$$d_t = \frac{1}{44}\sum_i \left(e^2_{i,t,\text{model}} - e^2_{i,t,\text{ST-MARS}}\right), \qquad \text{DM} = \frac{\bar{d}}{\sqrt{\hat{\sigma}^2_d / T}} \sqrt{\frac{T-1}{T}}, \quad T = 36.$$

Faktor $\sqrt{(T-1)/T}$ adalah koreksi sampel kecil Harvey, Leybourne, dan Newbold untuk ramalan satu langkah, dan nilai $p$ dua sisi diambil dari distribusi $t_{T-1}$. `[RUJUKAN DIPERLUKAN: Diebold dan Mariano (1995); Harvey dkk. (1997)]` DM negatif berarti model lebih akurat dari ST-MARS. Rata-rata per bulan dipakai karena galat 44 grid pada bulan yang sama sangat berkorelasi (Residual Moran's I sekitar 0,6), sehingga 1.584 baris test tidak dapat dianggap 1.584 pengamatan bebas.

### 2.5 Periode El Niño

Bulan El Niño adalah bulan test dengan Niño 3.4 ≥ 0,5 di data mentah: Mei 2023 sampai April 2024 (12 bulan). Untuk periode ini dilaporkan RMSE dan PICP ACP.

## 3. Algoritma

1. Muat 12 berkas prediksi dan pastikan baris semuanya sejajar dengan ST-MARS.
2. Untuk setiap model: bentuk interval split conformal dari skor val, lalu jalankan ACP bulan demi bulan di test (urut Januari 2023 sampai Desember 2025). Setiap bulan: hitung lebar per grid, catat meleset atau tidak, perbarui $\alpha_{i,t}$, dan tambahkan galat bulan itu ke kumpulan skor.
3. Hitung PICP, MPIW, dan Winkler untuk kedua metode, serta sensitivitas $\gamma$ untuk ST-MARS.
4. Hitung uji DM setiap model terhadap ST-MARS di test.
5. Hitung RMSE dan PICP ACP pada 12 bulan El Niño.
6. Gabungkan metrik val dan test, DM, interval, dan El Niño ke `metrics_all_final.csv`.
7. Gambar cakupan bulanan Conformalized ST-MARS dan peta RMSE serta PICP per grid.

## 8. Panduan membaca output

### Interval: split conformal vs ACP (test, 1.584 baris)

| Model | PICP split | PICP ACP | MPIW ACP (mm) | Winkler split | Winkler ACP |
|---|---:|---:|---:|---:|---:|
| ST-MARS | 0,905 | 0,898 | 268,2 | 414,8 | 414,3 |
| MARS-TMC | 0,911 | 0,900 | 268,7 | 413,9 | 415,1 |
| Hybrid ST-MARS + LGBM | 0,888 | 0,883 | 269,2 | 415,9 | 417,3 |
| ST-Ridge | 0,896 | 0,894 | 271,9 | 417,9 | 420,3 |
| SETAR-Forest | 0,901 | 0,893 | 272,0 | 422,2 | 423,8 |
| LightGBM | 0,881 | 0,883 | 279,2 | 427,8 | 425,0 |
| ST-KAN | 0,886 | 0,883 | 274,2 | 423,9 | 425,3 |
| Klimatologi | 0,919 | 0,899 | 312,2 | 457,0 | 464,5 |

1. Semua model mencapai cakupan 0,88 sampai 0,92, dekat target 0,90. Conformal bekerja untuk model apa pun, termasuk klimatologi yang tidak punya informasi bulanan sama sekali.
2. Split conformal sedikit kelebihan cakupan pada ST-MARS (0,905), karena galat val (RMSE 105,5) lebih besar dari galat test (97,1): val 2020 sampai 2022 adalah La Niña yang basah. ACP membawa cakupan ke 0,898 dan mempersempit interval dari 277,0 ke 268,2 mm.
3. Conformalized ST-MARS dengan ACP punya interval tersempit (268,2 mm) dan skor Winkler terbaik kedua (414,3, hanya kalah dari split MARS-TMC 413,9). Akurasi titik yang lebih baik langsung menjadi interval yang lebih sempit.
4. Model lentur (LightGBM, ST-KAN, Hybrid) sedikit kekurangan cakupan (0,883). Galat val-nya tidak mewakili galat test dengan baik.

### Sensitivitas γ (ST-MARS)

| γ | PICP | MPIW | Winkler |
|---:|---:|---:|---:|
| 0 | 0,900 | 269,6 | 418,4 |
| 0,005 | 0,898 | 268,3 | 415,7 |
| 0,01 | 0,898 | 268,2 | 414,3 |
| 0,02 | 0,898 | 268,3 | 414,1 |
| 0,05 | 0,896 | 277,7 | 422,9 |

Dengan γ = 0, skor tetap diperbarui setiap bulan dan cakupannya sudah 0,900. Jadi sebagian besar perbaikan dibandingkan split conformal datang dari pembaruan skor secara *online*. Pembaruan $\alpha$ menambah sedikit ketajaman (Winkler 418,4 menjadi 414,3). Hasilnya stabil untuk γ 0,005 sampai 0,02. Pada γ = 0,05, $\alpha$ berayun terlalu kuat dan interval melebar.

### Cakupan per bulan (`nb07_coverage_st_mars.png`)

Cakupan rata-rata 0,90 menyembunyikan variasi bulanan yang besar:

- Mei sampai Oktober 2023, awal El Niño dan musim kemarau: cakupan hampir 1. Hujan kemarau kecil sehingga galatnya kecil.
- Desember 2023 (0,61) dan Januari 2024 (0,80): awal musim hujan di bawah El Niño. Galatnya terbelah, sekitar separuh grid lebih basah dan separuh lebih kering dari prediksi.
- Oktober 2024 (0,80): semua 44 grid lebih kering dari prediksi.
- Mei 2025 (0,36): 98% grid jauh lebih basah dari prediksi. Ini kemarau basah yang tidak terbaca dari indeks iklim bulan sebelumnya.
- Oktober dan November 2025 (0,75 dan 0,71).

Pada bulan-bulan itu seluruh Jawa meleset ke arah yang sama, sesuai dengan Residual Moran's I sekitar 0,63. ACP tidak dapat mencegah meleset serempak seperti ini. ACP hanya bereaksi setelah meleset, dan dengan γ = 0,01 reaksinya sengaja lambat. Garis ACP dan split hampir berimpit sepanjang test.

### Peta per grid (`nb07_peta_rmse_coverage.png`)

RMSE dan PICP per grid berkorelasi −0,88. Grid dengan galat besar paling sering meleset:

| Grid | Wilayah | RMSE test | PICP ACP |
|---|---|---:|---:|
| J13 | Garut (selatan) | 155,2 | 0,72 |
| J09 | Sukabumi | 156,0 | 0,75 |
| J16 | Tasikmalaya | 155,2 | 0,78 |
| J06 | Jakarta | 65,7 | 0,97 |
| J42 | Jember | 69,6 | 0,97 |

Penyebabnya, skor kalibrasi diambil dari semua grid sekaligus, sehingga lebar interval hampir sama untuk setiap grid. Lereng selatan Jawa Barat yang paling basah mendapat interval yang terlalu sempit, sedangkan pantai utara dan Jawa Timur mendapat interval yang terlalu lebar. Cakupan 90% hanya berlaku rata-rata, tidak per lokasi. Perbaikan yang wajar adalah conformal per kelompok grid (Mondrian) atau skor yang dinormalisasi dengan simpangan baku galat per grid (Vovk dkk., 2022).

### Tabel akhir (`metrics_all_final.csv`, test)

| Model | RMSE | SS | F1 kering | F1 basah | DM vs ST-MARS | p | RMSE El Niño | PICP ACP El Niño |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ST-MARS | 97,13 | 0,213 | 0,289 | 0,543 | | | 96,17 | 0,917 |
| MARS-TMC | 97,34 | 0,210 | 0,390 | 0,544 | 0,35 | 0,73 | 96,55 | 0,919 |
| Hybrid ST-MARS + LGBM | 97,84 | 0,202 | 0,521 | 0,552 | 0,39 | 0,70 | 93,03 | 0,926 |
| ST-Ridge | 97,84 | 0,202 | 0,242 | 0,530 | 0,49 | 0,63 | 94,18 | 0,928 |
| SETAR-Forest | 98,25 | 0,195 | 0,239 | 0,528 | 0,70 | 0,49 | 95,17 | 0,926 |
| SETAR-Tree | 98,86 | 0,185 | 0,242 | 0,528 | 1,08 | 0,29 | 95,14 | 0,926 |
| MARS-TM | 99,63 | 0,172 | 0,122 | 0,562 | 2,21 | 0,03 | 96,50 | 0,913 |
| ST-KAN | 101,43 | 0,142 | 0,526 | 0,563 | 1,90 | 0,07 | 99,39 | 0,902 |
| LightGBM | 103,15 | 0,113 | 0,638 | 0,514 | 1,81 | 0,08 | 95,29 | 0,919 |
| MARS-T | 103,98 | 0,098 | 0,321 | 0,498 | 2,32 | 0,03 | 97,53 | 0,920 |
| Klimatologi | 109,49 | 0 | 0 | 0,400 | 2,53 | 0,02 | 100,27 | 0,934 |
| SNaive | 143,54 | −0,719 | 0,120 | 0,468 | 3,58 | 0,001 | 165,36 | 0,850 |

DM positif berarti model lebih buruk dari ST-MARS.

1. ST-MARS punya RMSE test terkecil. Uji DM menunjukkan selisihnya dengan MARS-TMC, Hybrid, ST-Ridge, dan kedua SETAR tidak signifikan (p 0,29 sampai 0,73). Dengan 36 bulan test, kelima model ini setara secara statistik.
2. ST-MARS signifikan lebih baik dari MARS-TM dan MARS-T (p 0,03), klimatologi (p 0,02), dan SNaive (p 0,001). Keunggulan atas ST-KAN dan LightGBM hanya marginal (p 0,07 dan 0,08).
3. Pada 12 bulan El Niño, Hybrid paling akurat (RMSE 93,0), disusul ST-Ridge (94,2). Cakupan ACP semua model di atas 0,90 pada periode ini, karena sebagian besar bulan El Niño jatuh di musim kemarau.

## 9. Jawaban RQ

RQ1 (komponen spasial). Tahap ablasi yang signifikan adalah penambahan variabel meteorologi dan indeks iklim: MARS-T 103,98 menjadi MARS-TMC 97,34. Penambahan komponen spasial (MARS-TMC ke ST-MARS) hanya menurunkan RMSE 0,2 mm dan tidak signifikan (DM p = 0,73). Spatial lag tidak pernah dipilih oleh MARS. Informasi tetangga sudah terbawa lewat `y_lag1` dan klimatologi grid. Residual Moran's I semua model tetap sekitar 0,6 dan signifikan, artinya galat masih berkorelasi spasial, terutama karena bulan-bulan ketika seluruh Jawa meleset ke arah yang sama.

RQ2 (pembanding nonlinear). SETAR-Tree menjadi model linear (satu daun), SETAR-Forest median setara dengan model linear, sedangkan LightGBM dan ST-KAN lebih buruk dalam RMSE tetapi jauh lebih baik dalam mendeteksi bulan kering (F1 0,64 dan 0,53 vs 0,29). Tidak ada model nonlinear yang signifikan mengalahkan ST-MARS. Sinyal nonlinear dalam curah hujan bulanan Jawa lemah, dan model yang terlalu lentur kehilangan akurasi rata-rata.

RQ3 (interval ACP). Conformalized ST-MARS dengan ACP mencapai cakupan 0,898 di test dan 0,917 pada periode El Niño, dengan interval tersempit di antara semua model (268 mm). Cakupan rata-rata terjaga melewati pergeseran La Niña ke El Niño, tetapi tidak per bulan (turun sampai 0,36 pada Mei 2025) dan tidak per lokasi (0,72 di Garut selatan).

RQ4 (tafsiran). Tiga model yang sangat berbeda bentuknya sepakat bahwa efek Niño 3.4 berubah di sekitar −0,3: knot ST-MARS di −0,31, titik balik SHAP LightGBM tepat di atas −0,3, dan dataran pada kurva efek ST-KAN di −0,3 sampai 0. Di atas ambang itu, curah hujan turun lebih curam ketika Niño 3.4 naik.
## Rujukan

- Vovk, V., Gammerman, A., & Shafer, G. (2022). *Algorithmic learning in a random world* (2nd ed.). Springer. https://doi.org/10.1007/978-3-031-06649-8
- Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). Distribution-free predictive inference for regression. *Journal of the American Statistical Association, 113*(523), 1094–1111. https://doi.org/10.1080/01621459.2017.1307116
- Angelopoulos, A. N., & Bates, S. (2023). Conformal prediction: A gentle introduction. *Foundations and Trends in Machine Learning, 16*(4), 494–591. https://doi.org/10.1561/2200000101
- Gibbs, I., & Candès, E. (2021). Adaptive conformal inference under distribution shift. *Advances in Neural Information Processing Systems, 34*. https://arxiv.org/abs/2106.00170
- Zaffran, M., Féron, O., Goude, Y., Josse, J., & Dieuleveut, A. (2022). Adaptive conformal predictions for time series. *Proceedings of the 39th International Conference on Machine Learning, PMLR 162*, 25834–25866. https://proceedings.mlr.press/v162/zaffran22a.html
- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association, 102*(477), 359–378. https://doi.org/10.1198/016214506000001437
- Diebold dan Mariano (1995); Harvey, Leybourne, dan Newbold (1997) `[RUJUKAN DIPERLUKAN: verifikasi detail terbitan]`
