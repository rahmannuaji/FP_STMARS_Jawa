# NB 02: Ablation ST-MARS

Pendamping `02_ablation_st_mars.ipynb` (kernel R 4.5, paket `earth` dan `tseries`). Metrik dihitung oleh `notebooks/metrik.py` yang dipanggil dari R, sehingga rumusnya sama persis dengan notebook Python.

## 1. Tujuan dan posisi di pipeline

NB 02 menjawab RQ1: apakah menambahkan kelompok fitur meteorologi, indeks iklim, dan spasial secara bertahap ke MARS memperbaiki ramalan, dan apakah ST-MARS lebih baik dari pembanding linear ST-Ridge (NB 01). Notebook ini juga menghasilkan persamaan *hinge* dan knot untuk RQ4.

| | Berkas |
|---|---|
| Masukan | `data_fitur/dataset_st_features.csv` |
| Keluaran | `results/predictions/pred_mars_t.csv`, `pred_mars_tm.csv`, `pred_mars_tmc.csv`, `pred_st_mars.csv` dan `metrics_*.csv` padanannya |
| Tabel pendukung | `results/tables/tuning_st_mars.csv`, `evimp_st_mars.csv`, `knots_st_mars.csv`, `linearity_tests_grid.csv`, `ablation_anom_control.csv`, `sensitivity_2015_st_mars.csv` |
| Gambar | `results/figures/nb02_st_mars_plotmo.png` |

`pred_st_mars.csv` menjadi masukan NB 05 (Hybrid) dan NB 07 (Conformalized ST-MARS).

## 2. Landasan teori dan formulasi

### 2.1 MARS

MARS (Friedman, 1991) membangun model aditif dari fungsi basis *hinge*:

$$\hat{y} = \beta_0 + \sum_{m=1}^{M} \beta_m B_m(\mathbf{x}), \qquad B_m(\mathbf{x}) = \prod_{k=1}^{K_m} \max\!\left(0,\; s_{k,m}\,(x_{v(k,m)} - c_{k,m})\right),$$

dengan $c$ sebagai knot, $s = \pm 1$ arah *hinge*, dan $K_m$ derajat interaksi (1 untuk aditif, 2 untuk interaksi dua variabel). Setiap knot memecah satu prediktor menjadi dua garis dengan kemiringan berbeda, sehingga MARS dapat menangkap efek ambang, misalnya Niño 3.4 yang baru berpengaruh setelah melewati nilai tertentu.

Pembentukan model terdiri atas dua tahap:

1. *Forward pass*: secara rakus menambahkan pasangan basis $\max(0, x - c)$ dan $\max(0, c - x)$ yang paling menurunkan RSS, sampai `nk` term atau perbaikan $R^2$ di bawah 0,001.
2. *Backward pruning*: membuang term satu per satu. Untuk setiap ukuran model, subset terbaik disimpan, lalu ukuran dipilih dengan GCV:

$$\text{GCV}(M) = \frac{\text{RSS}/N}{\left(1 - C(M)/N\right)^2}, \qquad C(M) = M + d\,\frac{M - 1}{2},$$

dengan $d$ penalti per knot (bawaan `earth`: 2 untuk aditif, 3 untuk interaksi).

`evimp` meringkas kepentingan prediktor: `nsubsets` adalah jumlah subset hasil *pruning* yang memuat prediktor itu, sedangkan `gcv` dan `rss` adalah penurunan GCV dan RSS relatif (skala 0 sampai 100) ketika prediktor masuk model.

### 2.2 ST-MARS

ST-MARS (Xu dkk., 2013) memasukkan lag ruang-waktu ke MARS. Di sini prediktor ST-MARS adalah semua fitur $\le t-1$ dari NB 00, termasuk spatial lag $S_{i,t-k} = \sum_j w_{ij} y_{j,t-k}$ dan koordinat statis. Satu model global dilatih untuk 44 grid sekaligus.

### 2.3 Desain ablation

| Tahap | Kelompok fitur | Jumlah |
|---|---|---:|
| MARS-T | `y_lag1..3`, `y_lag12`, `y_roll3_mean`, `y_roll3_std`, `sin_m`, `cos_m`, `clim_train` | 9 |
| MARS-TM | + `T2M`, `RH2M`, `PS`, `WS10M`, `u_wind`, `v_wind` (lag 1) | 15 |
| MARS-TMC | + `nino34_lag1..3`, `dmi_lag1..3` | 21 |
| ST-MARS | + spatial lag (`S_queen_lag1`, `S_queen_lag2` atau `S_knn4_lag1` atau `S_idw_lag1`) + `lat`, `lon`, `elevation_m` | 25 sampai 26 |

Setiap tahap dituning dengan grid yang sama, sehingga perbedaan kinerjanya hanya berasal dari fitur.

### 2.4 Tuning di val

Grid tuning per tahap adalah 2 × 4 × 2 = 16 kombinasi:

- `degree` ∈ {1, 2}.
- Target ∈ {`raw`, `sqrt`, `log1p`, `anom`}. `anom` berarti $y_{i,t} - \bar{y}^{\text{train}}_{i,m}$. Semua target dikembalikan ke mm/bulan dan dipotong $\ge 0$ sebelum RMSE dihitung.
- `minspan` = `endspan` ∈ {bawaan `earth`, 528}.
- `nprune` dari 2 sampai jumlah term *forward pass*, `nk` = 101.

Untuk ST-MARS, ketiga skema W ikut bersaing, jadi totalnya 48 kombinasi. `nprune` dievaluasi dengan matriks basis *forward pass*: untuk setiap batas $k$, dipilih subset dengan GCV terkecil di antara ukuran $\le k$, lalu koefisiennya diestimasi ulang dengan kuadrat terkecil di train. Hasilnya identik dengan `update(fit, nprune = k)` (sudah dicek, RMSE val 110,5019 pada kedua cara), tetapi 100 kali lebih cepat. Model final dilatih ulang di train dengan konfigurasi terbaik, dan notebook memastikan RMSE val model final sama dengan hasil tuning.

### 2.5 Mengapa `endspan` = 528

`endspan` adalah jumlah observasi minimum antara knot dan ujung rentang prediktor, sedangkan `minspan` adalah jarak minimum antarknot. `earth` menghitungnya dalam satuan baris, dengan nilai bawaan sekitar belasan baris untuk N = 10.032.

Masalahnya, `nino34` dan `dmi` bernilai sama untuk ke-44 grid pada bulan yang sama. Knot di ujung rentang yang hanya didukung satu atau dua bulan kejadian ekstrem tampak didukung 44 sampai 88 baris. Pada percobaan awal dengan nilai bawaan, model GCV memuat `h(nino34_lag3 − 2,54)` dengan koefisien 1737 dan `h(−0,56 − dmi_lag2)` dengan koefisien 898. Keduanya menghafal El Niño 2015/2016 dan IOD negatif tertentu. IOD negatif kuat muncul lagi di val (2021 sampai 2022), sehingga RMSE val model GCV naik ke 115 sampai 120 mm.

Nilai 528 = 44 grid × 12 bulan memaksa setiap knot didukung setara satu tahun data. Dengan nilai ini GCV kembali dapat dipercaya: untuk ST-MARS Queen, model pilihan GCV (21 term) memberi RMSE val 105,6, hampir sama dengan model pilihan val (18 term, 105,5).

### 2.6 Asumsi dan keterbatasan

- Model global: satu set knot dan koefisien untuk 44 grid. Perbedaan lokasi hanya masuk lewat `clim_train`, `elevation_m`, dan koordinat.
- *Forward pass* bersifat rakus, sehingga prediktor yang sangat berkorelasi (lag Niño 3.4, tiga spatial lag) bisa saling menggantikan. Koefisien per lag harus ditafsirkan bersama.
- `nprune` dipilih di val, dan val juga dipakai NB 07 untuk kalibrasi interval. Pemakaian ganda ini sedikit optimistis, dan berlaku sama untuk semua model.

### 2.7 Uji prasyarat linearitas: Terasvirta dan BDS

Plan §5 meminta bukti bahwa hubungan dalam deret curah hujan tidak linear sebelum model nonlinear dipakai. Dua uji dijalankan untuk setiap grid pada deret anomali train $a_{i,t} = y_{i,t} - \bar{y}^{\text{train}}_{i,m}$ (2001 sampai 2019, 228 bulan), yaitu deret yang menjadi target ST-MARS.

Uji Terasvirta (Teräsvirta dkk., 1993) menguji linearitas rata-rata bersyarat. Deret diregresikan pada lagnya, lalu residualnya diregresikan pada suku kuadrat dan kubik lag tersebut. Statistik *Lagrange multiplier* $nR^2$ dari regresi bantu ini menyebar $\chi^2$ di bawah $H_0$ linear. Notebook memakai lag 1, sesuai prediktor terkuat ST-MARS (`y_lag1`).

Uji BDS (Brock dkk., 1996) menguji apakah sebuah deret bebas stokastik dan berdistribusi identik (iid). Integral korelasi $C_m(\varepsilon)$ adalah peluang dua potongan sepanjang $m$ berjarak kurang dari $\varepsilon$. Di bawah iid berlaku $C_m(\varepsilon) = C_1(\varepsilon)^m$, sehingga

$$W_m(\varepsilon) = \sqrt{n}\,\frac{C_m(\varepsilon) - C_1(\varepsilon)^m}{\hat{\sigma}_m(\varepsilon)} \sim N(0, 1).$$

BDS diterapkan pada residual model AR (orde dipilih AIC, maksimum 12) agar ketergantungan linear sudah dibuang. Dimensi $m = 2$ dan 3 dipakai, dengan $\varepsilon$ sebesar satu simpangan baku. Penolakan $H_0$ berarti masih ada struktur yang tidak linear, termasuk varians yang berubah-ubah.

Kedua uji juga dijalankan pada versi terstandar $z_{i,t} = a_{i,t} / s_{i,m}$, dengan $s_{i,m}$ simpangan baku anomali grid $i$ pada bulan kalender $m$. Varians anomali musim hujan jauh lebih besar daripada musim kemarau, dan BDS akan menolak karena hal itu saja. Versi $z$ memisahkan efek musiman ini. Karena ada 44 uji per kolom, nilai $p$ juga dikoreksi dengan prosedur Benjamini dan Hochberg (1995) untuk mengendalikan *false discovery rate* pada 5%.

### 2.8 Ablation kontrol dengan target dikunci

Pada ablation utama setiap tahap boleh memilih transformasi target sendiri. MARS-TMC memilih `raw`, sedangkan tahap lain memilih `anom`. Akibatnya selisih MARS-TM ke MARS-TMC mencampur efek indeks iklim dengan efek pergantian target. Ablation kontrol mengambil konfigurasi terbaik di val untuk setiap tahap dengan syarat target `anom`, dari grid tuning yang sama, lalu melatih ulang dan menilainya di test. Setiap tahap dibandingkan dengan tahap sebelumnya memakai uji Diebold-Mariano dengan rumus yang sama seperti NB 07: selisih rugi kuadrat dirata-ratakan per bulan untuk 44 grid, dengan koreksi Harvey dkk. (1997) untuk $h = 1$.

### 2.9 Sensitivitas terhadap pergeseran MERRA-2 sejak 2015

NB 00 §8 menunjukkan bahwa MERRA-2 memuat lompatan tingkat sejak 2015 yang tidak ada di CHIRPS, terutama di J09, J13, J16, dan J43. Untuk melihat apakah model dapat dibantu, konfigurasi ST-MARS final (degree 1, target `anom`, span 528, Queen) dilatih ulang dengan tiga variasi. Untuk setiap variasi, `nprune` dipilih ulang di val:

1. Tambahan prediktor `post2015` (1 untuk tahun 2015 ke atas). Prediktor ini diketahui sebelumnya dari kalender, sehingga tidak membocorkan informasi.
2. Train hanya 2015 sampai 2019, yaitu era setelah lompatan.
3. Klimatologi (`clim_train`, sekaligus acuan anomali) dihitung dari train 2015 sampai 2019.

Ketiga variasi ini adalah uji sensitivitas. Model utama tidak diganti, karena pemilihannya sudah dikunci di val sebelum audit dilakukan.

## 3. Algoritma

1. Muat fitur, periksa jumlah baris per split dan NaN, lalu susun enam set fitur (tiga tahap ablation dan tiga varian W untuk ST-MARS).
2. Untuk setiap set dan setiap kombinasi `degree` × target × span: jalankan `earth` di train, bentuk matriks basis semua term untuk train dan val, lalu hitung RMSE val untuk setiap `nprune`. Simpan `nprune` terbaik, RMSE val terbaik, dan RMSE val model pilihan GCV.
3. Untuk setiap tahap, pilih kombinasi dengan RMSE val terkecil. Untuk ST-MARS, pemilihan ini sekaligus menentukan skema W.
4. Latih ulang model terbaik setiap tahap di train, prediksi ketiga split, dan ekspor `pred_<tahap>.csv`.
5. Panggil `python notebooks/metrik.py mars_t mars_tm mars_tmc st_mars` untuk menulis `metrics_*.csv`, lalu baca ulang dan tampilkan.
6. Ekstrak persamaan ST-MARS (`summary`, gaya `pmax`), `evimp`, dan tabel knot, lalu simpan grafik efek parsial (`plotmo`).
7. Uji prasyarat (dijalankan di bagian 5, sebelum tuning): untuk setiap grid, hitung uji Terasvirta dan BDS pada deret anomali train dan versi terstandarnya, lalu koreksi nilai $p$ dengan Benjamini-Hochberg.
8. Ablation kontrol: untuk setiap tahap, pilih konfigurasi `anom` terbaik di val, latih ulang, hitung RMSE test, catat fitur baru yang terpilih, dan uji DM terhadap tahap sebelumnya.
9. Sensitivitas 2015: latih ulang konfigurasi ST-MARS final dengan tiga variasi di §2.9, pilih `nprune` di val, lalu hitung RMSE dan bias test untuk J09, J13, J16 dan untuk 41 grid lain.

## 8. Panduan membaca output

### Konfigurasi terpilih

| Tahap | degree | Target | span | nprune | RMSE val |
|---|---:|---|---:|---:|---:|
| MARS-T | 2 | anom | bawaan | 14 | 108,2 |
| MARS-TM | 1 | anom | 528 | 20 | 104,7 |
| MARS-TMC | 1 | raw | 528 | 20 | 106,6 |
| ST-MARS (Queen) | 1 | anom | 528 | 18 | 105,5 |

Untuk ST-MARS, Queen dan kNN4 memberi RMSE val yang sama persis (105,5) karena model terbaiknya tidak memakai spatial lag sama sekali, sehingga kedua model identik. Queen terpilih karena berada di urutan pertama. IDW terbaik hanya mencapai 106,9.

### Ablation

| Model | RMSE val | RMSE test | SS test | F1 kering test | F1 basah test | Residual I test |
|---|---:|---:|---:|---:|---:|---:|
| ST-Ridge (NB 01) | 103,6 | 97,8 | 0,202 | 0,242 | 0,530 | 0,636 |
| MARS-T | 108,2 | 104,0 | 0,098 | 0,321 | 0,498 | 0,647 |
| MARS-TM | 104,7 | 99,6 | 0,172 | 0,122 | 0,562 | 0,631 |
| MARS-TMC | 106,6 | 97,3 | 0,210 | 0,390 | 0,544 | 0,624 |
| ST-MARS | 105,5 | 97,1 | 0,213 | 0,289 | 0,543 | 0,627 |

Hal-hal yang perlu diperhatikan:

1. Di test, RMSE turun berurutan dari MARS-T (104,0) ke MARS-TM (99,6), MARS-TMC (97,3), dan ST-MARS (97,1). Penurunan terbesar datang dari meteorologi lokal (−4,4 mm), lalu indeks iklim (−2,3 mm). Tambahan fitur spasial hanya menurunkan 0,2 mm. Urutan ini berubah bila target dikunci `anom` (lihat ablation kontrol di bawah).
2. Di val urutannya tidak monoton: MARS-TM terbaik (104,7). Periode val (La Niña tiga tahun berturut-turut) adalah rezim yang tidak biasa, dan ranking antarmodel yang selisihnya kurang dari 2 mm tidak stabil antarperiode. Uji Diebold-Mariano di NB 07 menilai apakah selisih ini bermakna.
3. ST-MARS menyamai ST-Ridge. Di test ST-MARS sedikit lebih baik (97,1 vs 97,8), di val sedikit lebih buruk (105,5 vs 103,6). Keunggulan ST-MARS terletak pada deteksi bulan kering (F1 0,289 vs 0,242) dan pada knot yang dapat ditafsirkan, bukan pada akurasi rata-rata.
4. Model ST-MARS final tidak memilih spatial lag. Informasi tetangga bulan lalu sudah terwakili oleh `y_lag1` sel itu sendiri, karena Moran's I curah hujan bulanan sekitar 0,7 (NB 00). Komponen spasial yang terpilih adalah `elevation_m` dan `clim_train`.
5. Residual Moran's I hanya turun sedikit, dari 0,647 (MARS-T) ke 0,627 (ST-MARS), dan tetap signifikan ($p = 0{,}001$). Pola spasial galat yang tersisa menjadi sasaran NB 05.

### Uji prasyarat linearitas (`linearity_tests_grid.csv`)

Jumlah grid (dari 44) yang menolak $H_0$ pada taraf 5%:

| Uji | Anomali, $p$ mentah | Anomali, setelah BH | Terstandar, $p$ mentah | Terstandar, setelah BH |
|---|---:|---:|---:|---:|
| Terasvirta (lag 1) | 22 | 6 | 12 | 6 |
| BDS $m = 2$ | 30 | 29 | 24 | 21 |
| BDS $m = 3$ | 31 | 30 | 31 | 28 |

Orde AR terpilih umumnya 1 sampai 3 (39 dari 44 grid).

1. Bukti nonlinearitas pada rata-rata bersyarat lemah. Setelah koreksi BH hanya 6 grid yang menolak linearitas, dan untuk deret anomali keenamnya berada di Banten dan Jawa Barat (J05, J08, J10, J11, J14, J15). Hasil ini sejalan dengan pilihan `degree` 1 pada ST-MARS, SETAR-Tree yang berhenti di satu daun (NB 03), dan RMSE ST-Ridge yang setara dengan ST-MARS.
2. Bukti bahwa residual AR tidak iid kuat: BDS menolak di 29 sampai 30 grid. Setelah anomali distandarkan per bulan, penolakan BDS $m = 2$ turun menjadi 21 grid, sehingga sebagian penolakan berasal dari varians musiman. Sisanya dapat berasal dari pengelompokan varians atau dari perubahan tingkat deret, misalnya lompatan MERRA-2 sejak 2015. BDS tidak membedakan kedua sumber ini.
3. Jadi nonlinearitas yang dapat dimanfaatkan model rata-rata seperti MARS hanya terbatas. Struktur yang tersisa lebih banyak menyangkut varians, dan inilah yang ditangani interval conformal di NB 07.

### Ablation kontrol: target dikunci `anom` (`ablation_anom_control.csv`)

| Tahap | Konfigurasi `anom` terbaik di val | RMSE val | RMSE test | Selisih test vs tahap sebelumnya | DM | $p$ | Fitur baru yang terpilih |
|---|---|---:|---:|---:|---:|---:|---|
| MARS-T | degree 2, span bawaan, nprune 14 | 108,2 | 103,98 | | | | |
| MARS-TM | degree 1, span 528, nprune 20 | 104,7 | 99,63 | −4,35 | 1,65 | 0,108 | `T2M`, `RH2M`, `PS`, `u_wind` (lag 1) |
| MARS-TMC | degree 1, span 528, nprune 19 | 107,0 | 99,12 | −0,51 | 0,50 | 0,619 | `nino34_lag1`, `nino34_lag3` |
| ST-MARS | Queen, degree 1, span 528, nprune 18 | 105,5 | 97,13 | −1,99 | 2,34 | 0,025 | `elevation_m` |

DM positif berarti tahap ini lebih akurat dari tahap sebelumnya. Hanya MARS-TMC yang berubah dibandingkan ablation utama: dengan target `anom`, RMSE test-nya 99,12, bukan 97,34 seperti saat memakai target `raw`.

1. Dengan target yang sama, indeks iklim hanya menurunkan RMSE test 0,51 mm dan tidak signifikan ($p = 0{,}62$). Sebagian besar penurunan 2,3 mm pada ablation utama berasal dari pergantian target ke `raw`, bukan dari Niño 3.4 dan DMI.
2. Tahap ST-MARS menurunkan RMSE 1,99 mm dan signifikan ($p = 0{,}025$). Satu-satunya fitur baru yang terpilih adalah `elevation_m`. Spatial lag, `lat`, dan `lon` tetap tidak terpilih. Komponen "spasial" yang membantu adalah perbedaan ketinggian antarsel, bukan informasi tetangga bulan lalu.
3. Meteorologi lokal tetap memberi penurunan terbesar (−4,35 mm), tetapi dengan 36 bulan test selisih ini belum signifikan ($p = 0{,}11$).

### Sensitivitas pergeseran 2015 (`sensitivity_2015_st_mars.csv`)

| Varian | nprune | RMSE val | RMSE test | RMSE test J09, J13, J16 | RMSE test 41 grid lain | Bias test J09, J13, J16 |
|---|---:|---:|---:|---:|---:|---:|
| Utama: train dan klimatologi 2000 sampai 2019 | 18 | 105,47 | 97,13 | 155,48 | 91,41 | +42,05 |
| + prediktor `post2015` | 18 | 105,47 | 97,13 | 155,48 | 91,41 | +42,05 |
| Train 2015 sampai 2019 saja | 6 | 98,90 | 100,27 | 148,64 | 95,78 | +29,21 |
| Klimatologi dari train 2015 sampai 2019 | 39 | 107,57 | 101,96 | 155,84 | 96,85 | +22,75 |

Bias positif berarti model terlalu rendah.

1. `post2015` tidak pernah dipilih MARS, sehingga hasilnya sama persis dengan model utama. Lompatan 2015 hanya terjadi di beberapa sel, sedangkan prediktor ini menggeser semua sel sekaligus.
2. Melatih hanya pada 2015 sampai 2019 menurunkan bias di J09, J13, dan J16 (+42 menjadi +29 mm) dan memberi RMSE val terbaik (98,9). Namun RMSE test naik menjadi 100,3 karena model hanya belajar dari lima tahun. Pemilihan murni berdasarkan val akan memilih varian ini, padahal di test varian ini kalah. Val 2020 sampai 2022 yang basah lebih mirip era setelah 2015, sehingga val tidak netral terhadap pilihan ini.
3. Klimatologi 2015 sampai 2019 menurunkan bias paling banyak (+22,8 mm), tetapi RMSE val dan test sama-sama memburuk. Lima tahun terlalu sedikit untuk menaksir rata-rata 528 pasangan grid dan bulan.
4. Tidak ada varian yang memperbaiki RMSE test, dan di ketiga grid tersebut RMSE tetap sekitar 150 mm. Galat besar di sana tidak cukup dijelaskan oleh pergeseran tingkat. Model utama dipertahankan, dan kelemahan ini dicatat sebagai keterbatasan data.

### Persamaan dan knot ST-MARS

Model final memakai 18 term dan 10 prediktor, semuanya aditif (degree 1), dengan target anomali:

$$\hat{y}_{i,t} = \bar{y}^{\text{train}}_{i,m} + 86{,}64 + \sum_{m=1}^{17} \beta_m B_m(\mathbf{x}_{i,t-1}).$$

Knot yang relevan untuk RQ4 (lengkap di `knots_st_mars.csv`):

| Prediktor | Knot | Kemiringan di bawah knot | Kemiringan di atas knot |
|---|---:|---:|---:|
| `nino34_lag1` | −0,31 | −30,2 mm per °C (makin dingin makin basah) | −61,1 mm per °C |
| `nino34_lag2` | 0,85 | +43,1 mm per °C | +61,7 mm per °C |
| `y_lag1` | 118,7 mm | +0,55 per mm | +0,17 per mm |
| `T2M_lag1` | 27,54 °C | +24,6 mm per °C | +35,2 mm per °C |
| `RH2M_lag1` | 81,94% | +3,45 mm per % | datar |
| `elevation_m` | 141,3 m | +0,25 mm per m | +0,14 mm per m |

Kemiringan dihitung dari koefisien *hinge* dengan arah tanda yang sudah disesuaikan, sehingga angka positif berarti hujan naik bila prediktor naik.

Cara membacanya:

- `nino34_lag1` dan `nino34_lag2` harus dibaca bersama. Kedua lag berkorelasi tinggi, dan tandanya berlawanan. Efek bersihnya bergantung pada perubahan Niño 3.4 dari dua bulan lalu ke bulan lalu. Saat Niño 3.4 naik di atas −0,31 (menuju El Niño), lag 1 menurunkan hujan sekitar 61 mm per °C. Saat Niño 3.4 dua bulan lalu sudah di atas 0,85, lag 2 mengembalikan sebagian. Arti fisisnya: hujan bulan depan paling turun ketika El Niño sedang menguat.
- `y_lag1` punya knot di 118,7 mm. Di bawahnya, setiap 1 mm hujan bulan lalu menambah 0,55 mm ramalan; di atasnya hanya 0,17 mm. Persistensi hujan kuat saat kering dan melemah saat basah. Inilah lengkungan yang tampak pada residual ST-Ridge di NB 01.
- `RH2M_lag1` hanya berpengaruh di bawah 81,94%: udara yang lebih kering bulan lalu menurunkan hujan, sedangkan di atas ambang itu kelembapan tidak menambah apa pun.
- DMI dan spatial lag tidak terpilih. Setelah `endspan` dinaikkan, knot DMI tidak lagi didukung cukup data untuk lolos *pruning*.

### Grafik efek parsial

`nb02_st_mars_plotmo.png` menampilkan efek setiap prediktor ketika prediktor lain ditahan di median, pada skala target model (anomali, mm). Garis patah menunjukkan lokasi knot. Bentuk `nino34_lag1` (turun landai, lalu dua kali lebih curam setelah sekitar −0,3) dan `RH2M_lag1` (naik lalu datar setelah sekitar 82%) adalah contoh efek ambang yang tidak dapat ditangkap ST-Ridge.

## Rujukan

- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B (Methodological), 57*(1), 289–300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x
- Brock, W. A., Dechert, W. D., Scheinkman, J. A., & LeBaron, B. (1996). A test for independence based on the correlation dimension. *Econometric Reviews, 15*(3), 197–235. https://doi.org/10.1080/07474939608800353
- Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics, 13*(3), 253–263.
- Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting, 13*(2), 281–291. https://doi.org/10.1016/S0169-2070(96)00719-4
- Teräsvirta, T., Lin, C.-F., & Granger, C. W. J. (1993). Power of the neural network linearity test. *Journal of Time Series Analysis, 14*(2), 209–220.
