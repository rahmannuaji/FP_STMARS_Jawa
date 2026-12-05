# NB 02: Ablation ST-MARS

Pendamping `02_ablation_st_mars.ipynb` (kernel R 4.5, paket `earth`). Metrik dihitung oleh `notebooks/metrik.py` yang dipanggil dari R, sehingga rumusnya sama persis dengan notebook Python.

## 1. Tujuan dan posisi di pipeline

NB 02 menjawab RQ1: apakah menambahkan kelompok fitur meteorologi, indeks iklim, dan spasial secara bertahap ke MARS memperbaiki ramalan, dan apakah ST-MARS lebih baik dari pembanding linear ST-Ridge (NB 01). Notebook ini juga menghasilkan persamaan *hinge* dan knot untuk RQ4.

| | Berkas |
|---|---|
| Masukan | `data_fitur/dataset_st_features.csv` |
| Keluaran | `results/predictions/pred_mars_t.csv`, `pred_mars_tm.csv`, `pred_mars_tmc.csv`, `pred_st_mars.csv` dan `metrics_*.csv` padanannya |
| Tabel pendukung | `results/tables/tuning_st_mars.csv`, `evimp_st_mars.csv`, `knots_st_mars.csv` |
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

## 3. Algoritma

1. Muat fitur, periksa jumlah baris per split dan NaN, lalu susun enam set fitur (tiga tahap ablation dan tiga varian W untuk ST-MARS).
2. Untuk setiap set dan setiap kombinasi `degree` × target × span: jalankan `earth` di train, bentuk matriks basis semua term untuk train dan val, lalu hitung RMSE val untuk setiap `nprune`. Simpan `nprune` terbaik, RMSE val terbaik, dan RMSE val model pilihan GCV.
3. Untuk setiap tahap, pilih kombinasi dengan RMSE val terkecil. Untuk ST-MARS, pemilihan ini sekaligus menentukan skema W.
4. Latih ulang model terbaik setiap tahap di train, prediksi ketiga split, dan ekspor `pred_<tahap>.csv`.
5. Panggil `python notebooks/metrik.py mars_t mars_tm mars_tmc st_mars` untuk menulis `metrics_*.csv`, lalu baca ulang dan tampilkan.
6. Ekstrak persamaan ST-MARS (`summary`, gaya `pmax`), `evimp`, dan tabel knot, lalu simpan grafik efek parsial (`plotmo`).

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

1. Di test, RMSE turun berurutan dari MARS-T (104,0) ke MARS-TM (99,6), MARS-TMC (97,3), dan ST-MARS (97,1). Penurunan terbesar datang dari meteorologi lokal (−4,4 mm), lalu indeks iklim (−2,3 mm). Tambahan fitur spasial hanya menurunkan 0,2 mm.
2. Di val urutannya tidak monoton: MARS-TM terbaik (104,7). Periode val (La Niña tiga tahun berturut-turut) adalah rezim yang tidak biasa, dan ranking antarmodel yang selisihnya kurang dari 2 mm tidak stabil antarperiode. Uji Diebold-Mariano di NB 07 menilai apakah selisih ini bermakna.
3. ST-MARS menyamai ST-Ridge. Di test ST-MARS sedikit lebih baik (97,1 vs 97,8), di val sedikit lebih buruk (105,5 vs 103,6). Keunggulan ST-MARS terletak pada deteksi bulan kering (F1 0,289 vs 0,242) dan pada knot yang dapat ditafsirkan, bukan pada akurasi rata-rata.
4. Model ST-MARS final tidak memilih spatial lag. Informasi tetangga bulan lalu sudah terwakili oleh `y_lag1` sel itu sendiri, karena Moran's I curah hujan bulanan sekitar 0,7 (NB 00). Komponen spasial yang terpilih adalah `elevation_m` dan `clim_train`.
5. Residual Moran's I hanya turun sedikit, dari 0,647 (MARS-T) ke 0,627 (ST-MARS), dan tetap signifikan ($p = 0{,}001$). Pola spasial galat yang tersisa menjadi sasaran NB 05.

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
