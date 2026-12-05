# NB 03: SETAR-Tree dan SETAR-Forest

Pendamping `03_setar_tree_and_forest.ipynb` (kernel R 4.5, paket `setartree` 0.2.1). Metrik dihitung oleh `notebooks/metrik.py` yang dipanggil dari R.

## 1. Tujuan dan posisi di pipeline

NB 03 menguji pesaing langsung ST-MARS dari keluarga model ambang (*threshold*). SETAR-Tree membagi data menjadi rezim dengan batas tegas lalu memasang regresi linear di setiap rezim, sedangkan ST-MARS memakai *hinge* yang kontinu. Kedua model dilatih dengan fitur yang sama untuk RQ2.

| | Berkas |
|---|---|
| Masukan | `data_fitur/dataset_st_features.csv` |
| Keluaran | `results/predictions/pred_setar_tree.csv`, `pred_setar_forest.csv` dan `metrics_*.csv` padanannya |
| Tabel pendukung | `results/tables/tuning_setar.csv` |

## 2. Landasan teori dan formulasi

### 2.1 SETAR dan SETAR-Tree

Model SETAR klasik membagi deret menjadi dua rezim menurut nilai lag-nya sendiri:

$$y_t = \begin{cases} \mathbf{x}_t^\top \boldsymbol{\beta}^{(1)} + \varepsilon_t, & x_{t,d} \le c \\ \mathbf{x}_t^\top \boldsymbol{\beta}^{(2)} + \varepsilon_t, & x_{t,d} > c \end{cases}$$

SETAR-Tree (Godahewa dkk., 2023) mengulang pembelahan ini secara rekursif seperti pohon keputusan, untuk banyak deret sekaligus (model global). Setiap daun memuat regresi linear (OLS) pada semua fitur. Di setiap simpul, algoritma mencari pasangan variabel $d$ dan ambang $c$ yang paling menurunkan RSS, lalu memutuskan apakah pembelahan layak:

- Uji linearitas: uji F apakah model dua rezim lebih baik dari satu model linear. Tingkat signifikansi awal 0,05 dibagi 2 di setiap tingkat kedalaman, sehingga pembelahan makin sulit di bawah.
- Penurunan galat: pembelahan harus menurunkan RSS minimal 3% (`error_threshold`).
- `stopping_criteria = "both"` (bawaan) mensyaratkan keduanya. `"error_imp"` hanya mensyaratkan penurunan galat.

### 2.2 SETAR-Forest

SETAR-Forest melatih banyak SETAR-Tree pada sampel *bagging* (80% baris) dengan signifikansi dan ambang galat yang diacak per pohon, lalu menggabungkan prediksinya. Cara bawaan paket adalah rata-rata. Notebook ini memakai median antarpohon (alasannya di §2.4).

### 2.3 Tuning di val

- SETAR-Tree: `stopping_criteria` ∈ {`both`, `error_imp`} × `depth` ∈ {2, 4, 1000} × target ∈ {`raw`, `anom`}, total 12 kombinasi.
- SETAR-Forest: 10 pohon, `depth` ∈ {2, 4, 1000} × target ∈ {`raw`, `anom`}, total 6 kombinasi, seed 42 untuk setiap forest.

Fitur yang dipakai adalah 26 fitur ST-MARS terpilih di NB 02 (W Queen).

### 2.4 Mengapa median dan bukan rata-rata

Daun yang kecil memasang OLS dengan 26 fitur yang saling berkorelasi, sehingga koefisiennya tidak stabil dan ekstrapolasinya bisa sangat jauh. Di val, forest dengan `depth` 1000 memuat pohon dengan 14 sampai 25 daun yang memprediksi sampai 131.106 mm. Satu pohon seperti itu cukup untuk merusak rata-rata 10 pohon, tetapi tidak menggeser median.

Bukti di val sebelum test disentuh: rata-rata meledak pada 4 dari 6 konfigurasi (RMSE val 115 sampai 388), sedangkan median stabil di 103,9 sampai 104,2 untuk keenamnya. Median ditetapkan sebagai desain.

Sebagai catatan transparansi, sempat dicoba memasukkan agregasi ke dalam pilihan val. Konfigurasi rata-rata dengan `depth` 2 dan target `anom` sedikit unggul di val (103,7 vs 103,9), tetapi RMSE test-nya meledak ke 992 mm karena satu pohon membelah di wilayah yang baru muncul di test. Pemilihan murni berdasarkan RMSE val tidak cukup ketika komponen model dapat mengekstrapolasi tanpa batas. Ketahanan (*robustness*) juga harus menjadi kriteria desain.

### 2.5 Asumsi dan keterbatasan

- Regresi OLS di daun tanpa regularisasi menjadi sumber ketidakstabilan utama. Ridge di daun kemungkinan akan menstabilkannya, tetapi tidak tersedia di paket `setartree`.
- Uji linearitas dirancang untuk lag deret waktu. Dengan 26 kovariat, kekuatan ujinya terbagi ke banyak kandidat pembelahan.

## 3. Algoritma

1. Muat fitur dan susun 26 fitur ST-MARS.
2. Latih 12 SETAR-Tree di train, prediksi semua baris, kembalikan ke mm, potong $\ge 0$, lalu hitung RMSE val, jumlah daun, dan prediksi maksimum.
3. Latih 6 SETAR-Forest di train. Ambil prediksi setiap pohon, lalu hitung RMSE val untuk agregasi rata-rata dan median.
4. Pilih SETAR-Tree dengan RMSE val terkecil, dan SETAR-Forest median dengan RMSE val terkecil.
5. Tampilkan bukti ledakan per pohon untuk forest terdalam.
6. Ekspor prediksi, panggil `metrik.py`, lalu tampilkan struktur pohon terpilih.

## 8. Panduan membaca output

### Tuning SETAR-Tree

Semua konfigurasi `both` menghasilkan satu daun, apa pun kedalamannya: uji linearitas tidak pernah menolak model linear. Dengan `error_imp`, pohon membelah menjadi 3 sampai 253 daun, tetapi RMSE val memburuk menjadi 158,7 (3 daun), 165 sampai 168 (8 daun), dan sekitar 384.000 (194 sampai 253 daun). Prediksi maksimumnya mencapai 5,2 juta mm. Setiap pembelahan memburukkan ramalan.

SETAR-Tree terpilih adalah satu daun (target `raw`), yang setara dengan regresi linear global pada 26 fitur. Ini temuan bermakna: algoritma ambang yang dirancang khusus untuk mencari rezim tidak menemukan rezim yang cukup kuat dalam data curah hujan bulanan Jawa.

### Tuning SETAR-Forest

| depth | Target | RMSE val (median) | RMSE val (rata-rata) | Daun per pohon |
|---:|---|---:|---:|---|
| 2 | raw | 104,2 | 114,9 | 1 sampai 4 |
| 4 | raw | 104,0 | 290,6 | 1 sampai 12 |
| 1000 | raw | 104,0 | 294,7 | 1 sampai 20 |
| 2 | anom | 104,2 | 103,7 | 1 sampai 4 |
| 4 | anom | 104,1 | 301,5 | 1 sampai 9 |
| 1000 | anom | 103,9 | 388,2 | 1 sampai 25 |

Forest terpilih: `depth` 1000, target `anom`, median, dengan RMSE val 103,9.

### Metrik

| Model | RMSE val | RMSE test | SS test | F1 kering test | F1 basah test | Residual I test |
|---|---:|---:|---:|---:|---:|---:|
| ST-Ridge | 103,6 | 97,8 | 0,202 | 0,242 | 0,530 | 0,636 |
| ST-MARS | 105,5 | 97,1 | 0,213 | 0,289 | 0,543 | 0,627 |
| SETAR-Tree | 103,9 | 98,9 | 0,185 | 0,242 | 0,528 | 0,641 |
| SETAR-Forest | 103,9 | 98,3 | 0,195 | 0,239 | 0,528 | 0,642 |

1. Kedua model SETAR setara dengan model linear dan sedikit kalah dari ST-MARS di test (1,1 sampai 1,7 mm).
2. Median forest berperilaku hampir seperti regresi linear yang di-*bagging*. Sebagian besar pohon hanya punya 1 sampai 6 daun, dan median memilih prediksi pohon yang "biasa".
3. Perbandingan dengan ST-MARS menunjukkan bahwa *hinge* kontinu lebih aman dari batas rezim yang tegas. *Hinge* hanya mengubah kemiringan setelah knot, dan `endspan` menjamin setiap knot didukung cukup data. Rezim SETAR memasang regresi baru yang terpisah di setiap daun, sehingga daun kecil langsung menjadi tidak stabil.
