# NB 07: Conformal (Split, ACP, dan ACP ternormalisasi 90%) dan evaluasi akhir

Pendamping `07_conformal_acp_and_final_evaluation.ipynb`.

## 1. Tujuan dan posisi di pipeline

NB 07 adalah tahap sintesis. Notebook ini menjawab RQ3 (apakah Conformalized ST-MARS dengan ACP menghasilkan interval 90% yang terkalibrasi melewati pergeseran La Niña ke El Niño) dan menyusun tabel akhir dua lapisan untuk RQ1 sampai RQ4: akurasi titik dan kualitas interval.

| | Berkas |
|---|---|
| Masukan | 12 berkas `results/predictions/pred_<model>.csv` dan `metrics_<model>.csv` dari NB 01 sampai NB 06, `data_mentah/rainfall_jawa_grid_2000_2025.csv` (indeks Niño 3.4), `data_fitur/train_quantiles_per_grid.csv` (skala per grid), `data_peta/ne_10m_land.geojson` |
| Keluaran | `results/tables/metrics_all_final.csv`, `results/predictions/intervals_conformal_test.csv`, `results/tables/acp_gamma_sensitivity_st_mars.csv`, `acp_normalization_sensitivity_st_mars.csv`, `coverage_per_grid_st_mars.csv` |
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

### 2.3 ACP ternormalisasi per grid

ACP di §2.2 memakai satu kumpulan skor untuk 44 grid, sehingga lebar interval hampir sama di semua grid. Grid yang hujannya besar dan bervariasi kuat mendapat interval yang terlalu sempit. ACP ternormalisasi membagi skor dengan skala grid $\hat{\sigma}_i$, lalu mengalikan kembali kuantilnya:

$$\tilde{s}_{j} = \frac{|y_j - \hat{y}_j|}{\hat{\sigma}_{i(j)}}, \qquad \hat{C}_{i,t} = \left[\max\!\left(0,\; \hat{y}_{i,t} - \hat{q}_{1-\alpha_{i,t}}\, \hat{\sigma}_i\right),\;\; \hat{y}_{i,t} + \hat{q}_{1-\alpha_{i,t}}\, \hat{\sigma}_i\right],$$

dengan $\hat{q}_{1-\alpha_{i,t}}$ kuantil dari skor ternormalisasi val dan test yang sudah terungkap. Pembaruan $\alpha_{i,t}$ sama seperti §2.2. Gagasan ini adalah conformal berbobot lokal: skor dibagi taksiran sebaran galat setempat, sehingga lebar interval mengikuti tingkat kesulitan setiap lokasi (Lei dkk., 2018). Karena $\hat{\sigma}_i$ hanya bergantung pada grid, skor ternormalisasi tetap dapat dipertukarkan bila skor aslinya dapat dipertukarkan per grid, dan jaminan jangka panjang ACP tetap berlaku.

Skala utama adalah $\hat{\sigma}_i$ = simpangan baku curah hujan train grid $i$ (`sd_train` dari NB 00). Skala ini dihitung dari train saja dan sama untuk ke-12 model, sehingga tidak membocorkan informasi. Pilihan ini mengikuti rekomendasi laporan audit, yang mencoba beberapa skala pada prediksi test ST-MARS. Pilihan skala dengan demikian tidak sepenuhnya buta terhadap test. Untuk keterbukaan, empat skala lain dilaporkan sebagai pembanding: tanpa skala (ACP global), simpangan baku residual train per grid, RMSE val per grid, dan simpangan baku train per grid dan bulan.

### 2.4 Metrik interval

$$\text{PICP} = \frac{1}{N}\sum \mathbb{1}\{L \le y \le U\}, \qquad \text{MPIW} = \frac{1}{N}\sum (U - L),$$

$$\text{Winkler} = \frac{1}{N}\sum \left[(U - L) + \frac{2}{\alpha}(L - y)\,\mathbb{1}\{y < L\} + \frac{2}{\alpha}(y - U)\,\mathbb{1}\{y > U\}\right].$$

PICP harus mendekati 0,90. MPIW mengukur ketajaman. Skor Winkler menggabungkan keduanya: lebar ditambah penalti 20 kali jarak meleset untuk $\alpha = 0{,}1$, sehingga makin kecil makin baik (Gneiting dan Raftery, 2007).

### 2.5 Uji Diebold-Mariano

Untuk membandingkan akurasi titik setiap model dengan ST-MARS, selisih rugi kuadrat dirata-ratakan per bulan untuk 44 grid:

$$d_t = \frac{1}{44}\sum_i \left(e^2_{i,t,\text{model}} - e^2_{i,t,\text{ST-MARS}}\right), \qquad \text{DM} = \frac{\bar{d}}{\sqrt{\hat{\sigma}^2_d / T}} \sqrt{\frac{T-1}{T}}, \quad \hat{\sigma}^2_d = \frac{1}{T}\sum_t (d_t - \bar{d})^2, \quad T = 36.$$

Statistik DM berasal dari Diebold dan Mariano (1995). Faktor $\sqrt{(T-1)/T}$ adalah koreksi sampel kecil Harvey dkk. (1997) untuk ramalan satu langkah, dan nilai $p$ dua sisi diambil dari distribusi $t_{T-1}$. Untuk $h = 1$, rumus ini sama dengan memakai varians sampel $\frac{1}{T-1}\sum_t (d_t - \bar{d})^2$ tanpa faktor tambahan. Versi sebelumnya memakai varians $\frac{1}{T-1}$ dan sekaligus mengalikan faktor $\sqrt{(T-1)/T}$, sehingga statistiknya terlalu kecil sekitar 1,4% dan nilai $p$ sedikit terlalu besar. Setelah diperbaiki, nilai $p$ turun paling banyak 0,007 dan tidak ada kesimpulan yang berubah. DM negatif berarti model lebih akurat dari ST-MARS. Rata-rata per bulan dipakai karena galat 44 grid pada bulan yang sama sangat berkorelasi (Residual Moran's I sekitar 0,6), sehingga 1.584 baris test tidak dapat dianggap 1.584 pengamatan bebas.

### 2.6 Periode El Niño

Bulan El Niño adalah bulan test dengan Niño 3.4 ≥ 0,5 di data mentah: Mei 2023 sampai April 2024 (12 bulan). Untuk periode ini dilaporkan RMSE serta PICP ACP dan ACP ternormalisasi.

## 3. Algoritma

1. Muat 12 berkas prediksi dan pastikan baris semuanya sejajar dengan ST-MARS.
2. Untuk setiap model: bentuk interval split conformal dari skor val, lalu jalankan ACP bulan demi bulan di test (urut Januari 2023 sampai Desember 2025). Setiap bulan: hitung lebar per grid, catat meleset atau tidak, perbarui $\alpha_{i,t}$, dan tambahkan galat bulan itu ke kumpulan skor. Ulangi ACP dengan skor yang dibagi `sd_train` grid masing-masing (ACP ternormalisasi).
3. Hitung PICP, MPIW, dan Winkler untuk ketiga metode, sensitivitas $\gamma$ untuk kedua varian ACP, dan perbandingan lima skala normalisasi untuk ST-MARS.
4. Hitung uji DM setiap model terhadap ST-MARS di test.
5. Hitung RMSE dan PICP ACP pada 12 bulan El Niño.
6. Gabungkan metrik val dan test, DM, interval, dan El Niño ke `metrics_all_final.csv`.
7. Gambar cakupan bulanan Conformalized ST-MARS dan peta RMSE serta PICP per grid untuk kedua varian ACP. Bandingkan J09, J13, dan J16 (lompatan MERRA-2 sejak 2015, NB 00) dengan 41 grid lain.

## 8. Panduan membaca output

### Interval: split conformal, ACP, dan ACP ternormalisasi (test, 1.584 baris)

| Model | PICP split | PICP ACP | MPIW ACP (mm) | Winkler split | Winkler ACP | PICP ACP-n | MPIW ACP-n (mm) | Winkler ACP-n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ST-MARS | 0,905 | 0,898 | 268,2 | 414,8 | 414,3 | 0,899 | 267,8 | 411,0 |
| MARS-TMC | 0,911 | 0,900 | 268,7 | 413,9 | 415,1 | 0,902 | 269,3 | 410,9 |
| Hybrid ST-MARS + LGBM | 0,888 | 0,883 | 269,2 | 415,9 | 417,3 | 0,888 | 270,4 | 410,9 |
| ST-Ridge | 0,896 | 0,894 | 271,9 | 417,9 | 420,3 | 0,896 | 271,9 | 415,4 |
| SETAR-Forest | 0,901 | 0,893 | 272,0 | 422,2 | 423,8 | 0,891 | 269,8 | 420,4 |
| LightGBM | 0,881 | 0,883 | 279,2 | 427,8 | 425,0 | 0,883 | 281,3 | 419,9 |
| ST-KAN | 0,886 | 0,883 | 274,2 | 423,9 | 425,3 | 0,886 | 276,8 | 422,1 |
| Klimatologi | 0,919 | 0,899 | 312,2 | 457,0 | 464,5 | 0,902 | 311,0 | 461,8 |

ACP-n adalah ACP ternormalisasi dengan `sd_train` per grid.

1. Semua model mencapai cakupan 0,88 sampai 0,92, dekat target 0,90. Conformal bekerja untuk model apa pun, termasuk klimatologi yang tidak punya informasi bulanan sama sekali.
2. Split conformal sedikit kelebihan cakupan pada ST-MARS (0,905), karena galat val (RMSE 105,5) lebih besar dari galat test (97,1): val 2020 sampai 2022 adalah La Niña yang basah. ACP membawa cakupan ke 0,898 dan mempersempit interval dari 277,0 ke 268,2 mm.
3. Conformalized ST-MARS dengan ACP punya interval tersempit (268,2 mm) dan skor Winkler terbaik kedua di antara split dan ACP global (414,3, hanya kalah dari split MARS-TMC 413,9). Akurasi titik yang lebih baik langsung menjadi interval yang lebih sempit.
4. Model lentur (LightGBM, ST-KAN, Hybrid) sedikit kekurangan cakupan (0,883). Galat val-nya tidak mewakili galat test dengan baik.
5. ACP ternormalisasi menurunkan skor Winkler untuk ke-12 model dibandingkan ACP global, dan untuk 11 dari 12 model dibandingkan split conformal (kecuali klimatologi). Cakupan rata-rata tetap 0,883 sampai 0,902, dan lebar rata-rata berubah paling banyak 3,3 mm. Perbaikannya datang dari pembagian lebar yang lebih tepat antargrid, bukan dari interval yang lebih lebar.

### Sensitivitas γ (ST-MARS)

| γ | PICP ACP | MPIW ACP | Winkler ACP | PICP ACP-n | MPIW ACP-n | Winkler ACP-n |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0,900 | 269,6 | 418,4 | 0,902 | 270,5 | 409,4 |
| 0,005 | 0,898 | 268,3 | 415,7 | 0,900 | 268,9 | 410,1 |
| 0,01 | 0,898 | 268,2 | 414,3 | 0,899 | 267,8 | 411,0 |
| 0,02 | 0,898 | 268,3 | 414,1 | 0,898 | 266,5 | 413,4 |
| 0,05 | 0,896 | 277,7 | 422,9 | 0,896 | 270,1 | 419,6 |

Dengan γ = 0, skor tetap diperbarui setiap bulan dan cakupannya sudah 0,900. Jadi sebagian besar perbaikan dibandingkan split conformal datang dari pembaruan skor secara *online*. Pembaruan $\alpha$ menambah sedikit ketajaman (Winkler 418,4 menjadi 414,3). Hasilnya stabil untuk γ 0,005 sampai 0,02. Pada γ = 0,05, $\alpha$ berayun terlalu kuat dan interval melebar. Pada ACP ternormalisasi, Winkler terbaik justru dicapai pada γ = 0 (409,4). Setelah skor dinormalisasi, pembaruan $\alpha$ per grid tidak lagi menambah ketajaman. γ tetap 0,01 karena nilai ini dikunci sebelum test dilihat.

### Pilihan skala normalisasi (`acp_normalization_sensitivity_st_mars.csv`)

| Skala $\hat{\sigma}$ | PICP | MPIW | Winkler | PICP grid min | PICP grid maks | SD PICP grid | PICP J09, J13, J16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tanpa skala (ACP global) | 0,898 | 268,2 | 414,3 | 0,722 | 0,972 | 0,056 | 0,750 |
| `sd_train` per grid (utama) | 0,899 | 267,8 | 411,0 | 0,833 | 0,972 | 0,041 | 0,843 |
| SD residual train per grid | 0,898 | 272,6 | 410,1 | 0,806 | 0,972 | 0,042 | 0,861 |
| RMSE val per grid | 0,895 | 278,6 | 405,6 | 0,806 | 0,972 | 0,041 | 0,935 |
| `sd_train` per grid dan bulan | 0,888 | 265,0 | 420,1 | 0,806 | 0,972 | 0,042 | 0,833 |

1. Ketiga skala per grid menaikkan cakupan grid terburuk dari 0,72 ke 0,81 sampai 0,83 dan menurunkan sebaran cakupan antargrid sekitar sepertiga (SD 0,056 menjadi 0,041).
2. RMSE val per grid memberi Winkler terbaik (405,6) dan cakupan J09, J13, J16 tertinggi (0,935), tetapi intervalnya paling lebar (278,6 mm). Skala ini juga memakai val dua kali, untuk skala dan untuk skor kalibrasi.
3. Skala per grid dan bulan memperburuk Winkler (420,1) dan menurunkan cakupan (0,888). Simpangan baku bulan kemarau kecil, sehingga interval bulan kemarau sempit dan mudah meleset saat terjadi kemarau basah seperti Mei 2025.
4. `sd_train` per grid dipertahankan sebagai skala utama karena paling sederhana, hanya memakai train, dan berlaku sama untuk semua model.

### Cakupan per bulan (`nb07_coverage_st_mars.png`)

Cakupan rata-rata 0,90 menyembunyikan variasi bulanan yang besar:

- Mei sampai Oktober 2023, awal El Niño dan musim kemarau: cakupan hampir 1. Hujan kemarau kecil sehingga galatnya kecil.
- Desember 2023 (0,61) dan Januari 2024 (0,80): awal musim hujan di bawah El Niño. Galatnya terbelah, sekitar separuh grid lebih basah dan separuh lebih kering dari prediksi.
- Oktober 2024 (0,80): semua 44 grid lebih kering dari prediksi.
- Mei 2025 (0,36): 98% grid jauh lebih basah dari prediksi. Ini kemarau basah yang tidak terbaca dari indeks iklim bulan sebelumnya.
- Oktober dan November 2025 (0,75 dan 0,71).

Pada bulan-bulan itu seluruh Jawa meleset ke arah yang sama, sesuai dengan Residual Moran's I sekitar 0,63. ACP tidak dapat mencegah meleset serempak seperti ini. ACP hanya bereaksi setelah meleset, dan dengan γ = 0,01 reaksinya sengaja lambat. Ketiga garis hampir berimpit sepanjang test. Normalisasi per grid tidak menolong pada bulan-bulan ini (Desember 2023: 0,64; Mei 2025: 0,34), karena masalahnya ada pada waktu, bukan lokasi.

### Peta per grid (`nb07_peta_rmse_coverage.png`)

Panel atas menampilkan RMSE test, panel tengah PICP ACP global, dan panel bawah PICP ACP ternormalisasi. Pada ACP global, RMSE dan PICP per grid berkorelasi −0,88. Setelah normalisasi, korelasinya melemah menjadi −0,69. Tabel per grid lengkap ada di `coverage_per_grid_st_mars.csv`.

| Grid | Wilayah | RMSE test | Bias test | PICP ACP | PICP ACP-n |
|---|---|---:|---:|---:|---:|
| J13 | Garut (selatan) | 155,2 | +43,8 | 0,72 | 0,83 |
| J09 | Sukabumi | 156,0 | +37,8 | 0,75 | 0,86 |
| J16 | Tasikmalaya | 155,2 | +44,5 | 0,78 | 0,83 |
| J43 | Banyuwangi | 127,2 | +42,8 | 0,83 | 0,83 |
| J06 | Jakarta | 65,7 | −11,5 | 0,97 | 0,97 |
| J42 | Jember | 69,6 | +1,5 | 0,97 | 0,92 |

Pada ACP global, skor kalibrasi diambil dari semua grid sekaligus, sehingga lebar interval hampir sama untuk setiap grid. Lereng selatan Jawa Barat mendapat interval yang terlalu sempit, sedangkan pantai utara dan Jawa Timur mendapat interval yang terlalu lebar. Normalisasi `sd_train` memperlebar interval di grid yang variabilitasnya tinggi dan mempersempitnya di grid yang tenang. Pendekatan lain untuk masalah yang sama adalah conformal per kelompok grid (Mondrian; Vovk dkk., 2022).

### J09, J13, J16 dibandingkan 41 grid lain

| Metode | Kelompok | RMSE | Bias | PICP | MPIW |
|---|---|---:|---:|---:|---:|
| ACP | J09, J13, J16 | 155,5 | +42,1 | 0,750 | 316,0 |
| ACP | 41 grid lain | 91,4 | +4,4 | 0,909 | 264,7 |
| ACP-n | J09, J13, J16 | 155,5 | +42,1 | 0,843 | 364,2 |
| ACP-n | 41 grid lain | 91,4 | +4,4 | 0,903 | 260,7 |

Normalisasi menaikkan cakupan ketiga grid ini dari 0,750 ke 0,843 dengan interval 48 mm lebih lebar, sementara 41 grid lain mendapat interval 4 mm lebih sempit dan cakupannya tetap sekitar 0,90. Cakupan ketiga grid masih di bawah 0,90. Galatnya bias, karena model terlalu rendah sekitar 42 mm, dan bias ini sejalan dengan lompatan tingkat MERRA-2 sejak 2015 (NB 00). `sd_train` dihitung dari 2000 sampai 2019, yang sebagian besar berada sebelum lompatan, sehingga skala ini masih terlalu kecil untuk era test. J43 Banyuwangi punya lompatan yang sama (bias +42,8) tetapi variabilitas train-nya lebih kecil, dan cakupannya tidak berubah (0,83).

### Tabel akhir (`metrics_all_final.csv`, test)

| Model | RMSE | SS | F1 kering | F1 basah | DM vs ST-MARS | p | RMSE El Niño | PICP ACP El Niño |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ST-MARS | 97,13 | 0,213 | 0,289 | 0,543 | | | 96,17 | 0,917 |
| MARS-TMC | 97,34 | 0,210 | 0,390 | 0,544 | 0,36 | 0,722 | 96,55 | 0,919 |
| Hybrid ST-MARS + LGBM | 97,84 | 0,202 | 0,521 | 0,552 | 0,40 | 0,694 | 93,03 | 0,926 |
| ST-Ridge | 97,84 | 0,202 | 0,242 | 0,530 | 0,50 | 0,624 | 94,18 | 0,928 |
| SETAR-Forest | 98,25 | 0,195 | 0,239 | 0,528 | 0,71 | 0,485 | 95,17 | 0,926 |
| SETAR-Tree | 98,86 | 0,185 | 0,242 | 0,528 | 1,09 | 0,282 | 95,14 | 0,926 |
| MARS-TM | 99,63 | 0,172 | 0,122 | 0,562 | 2,24 | 0,031 | 96,50 | 0,913 |
| ST-KAN | 101,43 | 0,142 | 0,526 | 0,563 | 1,93 | 0,062 | 99,39 | 0,902 |
| LightGBM | 103,15 | 0,113 | 0,638 | 0,514 | 1,84 | 0,075 | 95,29 | 0,919 |
| MARS-T | 103,98 | 0,098 | 0,321 | 0,498 | 2,35 | 0,024 | 97,53 | 0,920 |
| Klimatologi | 109,49 | 0 | 0 | 0,400 | 2,56 | 0,015 | 100,27 | 0,934 |
| SNaive | 143,54 | −0,719 | 0,120 | 0,468 | 3,63 | 0,001 | 165,36 | 0,850 |

DM positif berarti model lebih buruk dari ST-MARS.

1. ST-MARS punya RMSE test terkecil. Uji DM menunjukkan selisihnya dengan MARS-TMC, Hybrid, ST-Ridge, dan kedua SETAR tidak signifikan (p 0,28 sampai 0,72). Dengan 36 bulan test, kelima model ini setara secara statistik.
2. ST-MARS signifikan lebih baik dari MARS-TM (p 0,031), MARS-T (p 0,024), klimatologi (p 0,015), dan SNaive (p 0,001). Keunggulan atas ST-KAN dan LightGBM hanya marginal (p 0,062 dan 0,075).
3. Pada 12 bulan El Niño, Hybrid paling akurat (RMSE 93,0), disusul ST-Ridge (94,2). Cakupan ACP semua model di atas 0,90 pada periode ini, karena sebagian besar bulan El Niño jatuh di musim kemarau.

## 9. Jawaban RQ

RQ1 (komponen spasial). Pada ablation utama, penurunan terbesar datang dari variabel meteorologi dan indeks iklim: MARS-T 103,98 menjadi MARS-TMC 97,34. Penambahan komponen spasial (MARS-TMC ke ST-MARS) hanya menurunkan RMSE 0,2 mm dan tidak signifikan (DM p = 0,72). Namun MARS-TMC memakai target `raw`, sedangkan tahap lain memakai `anom`. Ablation kontrol dengan target dikunci `anom` (NB 02) memberi gambaran lain: meteorologi lokal −4,35 mm (p = 0,11), indeks iklim −0,51 mm (p = 0,62), dan tahap spasial −1,99 mm (p = 0,025). Fitur spasial yang terpilih hanya `elevation_m`. Spatial lag tidak pernah dipilih oleh MARS, karena informasi tetangga sudah terbawa lewat `y_lag1` dan klimatologi grid. Residual Moran's I semua model tetap sekitar 0,6 dan signifikan, artinya galat masih berkorelasi spasial, terutama karena bulan-bulan ketika seluruh Jawa meleset ke arah yang sama.

RQ2 (pembanding nonlinear). SETAR-Tree menjadi model linear (satu daun), SETAR-Forest median setara dengan model linear, sedangkan LightGBM dan ST-KAN lebih buruk dalam RMSE tetapi jauh lebih baik dalam mendeteksi bulan kering (F1 0,64 dan 0,53 vs 0,29). Tidak ada model nonlinear yang signifikan mengalahkan ST-MARS. Sinyal nonlinear dalam curah hujan bulanan Jawa lemah, dan model yang terlalu lentur kehilangan akurasi rata-rata.

RQ3 (interval ACP). Conformalized ST-MARS dengan ACP mencapai cakupan 0,898 di test dan 0,917 pada periode El Niño, dengan interval tersempit di antara semua model (268 mm). Cakupan rata-rata terjaga melewati pergeseran La Niña ke El Niño, tetapi tidak per bulan (turun sampai 0,36 pada Mei 2025) dan tidak per lokasi (0,72 di Garut selatan). ACP ternormalisasi per grid mempertahankan cakupan rata-rata (0,899) dan lebar (267,8 mm), memperbaiki Winkler (414,3 menjadi 411,0), dan menaikkan cakupan grid terburuk ke 0,83. Kesenjangan per bulan tidak berubah, karena penyebabnya adalah meleset serempak se-Jawa.

RQ4 (tafsiran). Tiga model yang sangat berbeda bentuknya sepakat bahwa efek Niño 3.4 berubah di sekitar −0,3: knot ST-MARS di −0,31, titik balik SHAP LightGBM tepat di atas −0,3, dan dataran pada kurva efek ST-KAN di −0,3 sampai 0. Di atas ambang itu, curah hujan turun lebih curam ketika Niño 3.4 naik.

## Rujukan

- Vovk, V., Gammerman, A., & Shafer, G. (2022). *Algorithmic learning in a random world* (2nd ed.). Springer. https://doi.org/10.1007/978-3-031-06649-8
- Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). Distribution-free predictive inference for regression. *Journal of the American Statistical Association, 113*(523), 1094–1111. https://doi.org/10.1080/01621459.2017.1307116
- Angelopoulos, A. N., & Bates, S. (2023). Conformal prediction: A gentle introduction. *Foundations and Trends in Machine Learning, 16*(4), 494–591. https://doi.org/10.1561/2200000101
- Gibbs, I., & Candès, E. (2021). Adaptive conformal inference under distribution shift. *Advances in Neural Information Processing Systems, 34*. https://arxiv.org/abs/2106.00170
- Zaffran, M., Féron, O., Goude, Y., Josse, J., & Dieuleveut, A. (2022). Adaptive conformal predictions for time series. *Proceedings of the 39th International Conference on Machine Learning, PMLR 162*, 25834–25866. https://proceedings.mlr.press/v162/zaffran22a.html
- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association, 102*(477), 359–378. https://doi.org/10.1198/016214506000001437
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics, 13*(3), 253–263.
- Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting, 13*(2), 281–291. https://doi.org/10.1016/S0169-2070(96)00719-4
