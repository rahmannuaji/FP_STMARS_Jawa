# NB 06: ST-KAN (B-spline terpelajari, PyTorch)

Pendamping `06_st_kan_pytorch.ipynb`.

## 1. Tujuan dan posisi di pipeline

NB 06 membandingkan *hinge spline* klasik ST-MARS dengan *spline* adaptif modern: jaringan Kolmogorov-Arnold (KAN) yang mempelajari fungsi B-spline di setiap sambungan. Fiturnya sama persis dengan model lain, jadi perbedaan kinerja berasal dari bentuk fungsinya (RQ2). Kurva B-spline yang dipelajari dibandingkan dengan knot ST-MARS dan SHAP LightGBM (RQ4).

| | Berkas |
|---|---|
| Masukan | `data_fitur/dataset_st_features.csv`, `results/tables/knots_st_mars.csv` |
| Keluaran | `results/predictions/pred_st_kan.csv`, `results/tables/metrics_st_kan.csv` |
| Tabel pendukung | `results/tables/tuning_st_kan.csv`, bobot `results/tables/st_kan_state.pt` |
| Gambar | `results/figures/nb06_st_kan_training.png`, `nb06_st_kan_splines.png`, `nb06_st_kan_partial.png` |

## 2. Landasan teori dan formulasi

### 2.1 Teorema representasi Kolmogorov-Arnold

Setiap fungsi kontinu $f: [0,1]^n \to \mathbb{R}$ dapat ditulis sebagai komposisi fungsi satu variabel dan penjumlahan:

$$f(\mathbf{x}) = \sum_{q=1}^{2n+1} \Phi_q\!\left(\sum_{p=1}^{n} \phi_{q,p}(x_p)\right).$$

KAN (Liu dkk., 2024) memakai bentuk ini sebagai arsitektur jaringan. MLP memasang bobot skalar di sambungan dan aktivasi tetap di simpul, sedangkan KAN memasang fungsi satu variabel yang dapat dipelajari di setiap sambungan, lalu simpul cukup menjumlahkan.

### 2.2 Lapisan KAN

Satu lapisan dengan $n_{\text{in}}$ masukan dan $n_{\text{out}}$ keluaran:

$$h_o = \sum_{i=1}^{n_{\text{in}}} \phi_{i,o}(x_i), \qquad \phi_{i,o}(x) = w^{b}_{i,o}\, \text{SiLU}(x) + \sum_{g=1}^{G+k} c_{i,o,g}\, B_{g,k}(x).$$

$B_{g,k}$ adalah basis B-spline orde $k = 3$ pada grid seragam $G = 8$ interval di $[-3, 3]$ (diperluas $k$ knot di setiap sisi). Suku SiLU menjaga gradien dan memberi bentuk dasar di luar rentang grid. Basis dihitung dengan rekursi Cox-de Boor:

$$B_{g,0}(x) = \mathbb{1}\{t_g \le x < t_{g+1}\}, \qquad B_{g,p}(x) = \frac{x - t_g}{t_{g+p} - t_g} B_{g,p-1}(x) + \frac{t_{g+p+1} - x}{t_{g+p+1} - t_{g+1}} B_{g+1,p-1}(x).$$

Notebook memeriksa bahwa basis orde 3 menjumlah 1 di dalam grid (sifat partisi satu), sebagai pengecekan bahwa rekursi diimplementasikan dengan benar.

### 2.3 Arsitektur ST-KAN

ST-KAN di sini adalah KAN dua lapis [28 → H → 1] dengan masukan 28 fitur spasio-temporal NB 00 yang distandarkan memakai rata-rata dan simpangan baku train. Kata "ST" merujuk ke fitur masukannya: lag waktu, spatial lag, dan indeks iklim. Arsitekturnya sendiri tidak memuat struktur graf spasial.

Target distandarkan dengan rata-rata dan simpangan baku train. Pelatihan memakai Adam *full-batch*, rugi MSE, *weight decay* $10^{-4}$, maksimum 1.500 epoch, dan *early stopping* dengan kesabaran 100 epoch pada RMSE val dalam mm. Bobot dengan RMSE val terbaik disimpan.

Grid tuning: target ∈ {`raw`, `anom`} × H ∈ {4, 8, 16} × laju belajar ∈ {0,01; 0,003}, total 12 kombinasi, seed 42.

### 2.4 Asumsi dan keterbatasan

- Grid spline tetap di [−3, 3] simpangan baku. Di luar rentang itu hanya suku SiLU yang bekerja. KAN asli memperbarui grid selama pelatihan; versi ini tidak.
- Lapisan kedua menerima keluaran lapisan pertama yang tidak dinormalisasi, sehingga sebagian masukannya bisa jatuh di luar grid.
- Kurva $\phi$ lapis pertama tidak sama dengan efek fitur terhadap prediksi, karena setiap kurva masih diolah lapisan kedua. Untuk tafsiran, yang lebih tepat dibaca adalah efek parsial seluruh jaringan.

## 3. Algoritma

1. Muat fitur, standarkan dengan statistik train, dan siapkan dua pilihan target.
2. Implementasikan lapisan KAN (basis Cox-de Boor dan suku SiLU), lalu periksa sifat partisi satu.
3. Untuk 12 kombinasi: latih jaringan *full-batch*, hitung RMSE val (mm) di setiap epoch, simpan bobot terbaik, dan berhenti setelah 100 epoch tanpa perbaikan.
4. Pilih kombinasi dengan RMSE val terkecil, pastikan RMSE val-nya sama, lalu bentuk prediksi semua split.
5. Hitung metrik PRD §2.5.
6. Gambar kurva $\phi$ lapis pertama dan efek parsial jaringan untuk `nino34_lag1`, `dmi_lag1`, `S_queen_lag1`, dan `y_lag1`, dengan knot ST-MARS sebagai garis merah.

## 8. Panduan membaca output

### Tuning

| Target | H | lr | Epoch terbaik | RMSE val |
|---|---:|---:|---:|---:|
| raw | 8 | 0,01 | 46 | 107,32 |
| raw | 8 | 0,003 | 100 | 107,88 |
| raw | 4 | 0,003 | 147 | 108,14 |
| raw | 4 | 0,01 | 85 | 108,83 |
| anom | 16 | 0,003 | 58 | 109,77 |

Konfigurasi terpilih: target `raw`, H = 8, lr 0,01. H = 8 berada di tengah grid; H = 16 lebih buruk di kedua laju belajar. Target `anom` kalah di semua konfigurasi, berkebalikan dengan ST-MARS.

`nb06_st_kan_training.png` menunjukkan RMSE val turun cepat sampai epoch 46, lalu naik terus. Jaringan mulai menghafal train setelah sekitar 50 epoch. *Early stopping* menyimpan bobot di titik terendah.

### Metrik

| Model | RMSE val | RMSE test | SS test | F1 kering test | F1 basah test | Residual I test |
|---|---:|---:|---:|---:|---:|---:|
| ST-MARS | 105,5 | 97,1 | 0,213 | 0,289 | 0,543 | 0,627 |
| LightGBM | 108,2 | 103,1 | 0,113 | 0,638 | 0,514 | 0,610 |
| ST-KAN | 107,3 | 101,4 | 0,142 | 0,526 | 0,563 | 0,628 |

1. ST-KAN kalah dari ST-MARS sekitar 4,3 mm di test, tetapi lebih baik dari LightGBM. Fleksibilitas B-spline tidak memberi keuntungan pada data yang sinyal nonlinearnya lemah dan rezimnya bergeser.
2. Seperti LightGBM, ST-KAN lebih baik mendeteksi bulan kering (F1 0,526) dan basah (F1 0,563, tertinggi di antara semua model) daripada ST-MARS. Model yang lebih lentur lebih berani menaruh prediksi jauh dari rata-rata.
3. RMSE train 65,7 mm vs val 107,3 mm: celahnya lebih kecil daripada LightGBM (50,3 vs 108,2), tetapi tetap lebar.

### Kurva B-spline dan efek parsial

Kedua gambar memakai rentang nilai train (minimum sampai maksimum). Garis merah adalah knot ST-MARS dari NB 02.

`nb06_st_kan_splines.png` menampilkan delapan kurva $\phi$ lapis pertama untuk setiap fitur, satu per unit tersembunyi. Kurvanya berbeda-beda arah, karena setiap unit mempelajari kombinasi yang berbeda. Kurva ini tidak dapat dibaca langsung sebagai efek fitur.

`nb06_st_kan_partial.png` lebih tepat untuk tafsiran. Grafik ini menampilkan prediksi jaringan ketika satu fitur divariasikan dan fitur lain ditahan di rata-rata train:

- `nino34_lag1`: prediksi turun dari sekitar 235 mm (Niño 3.4 = −1,8) ke sekitar 155 mm (Niño 3.4 = 2,3). Ada dataran pendek di −0,3 sampai 0, tepat di sekitar knot ST-MARS (−0,31), lalu penurunan menjadi lebih curam setelah 0. Ketiga model (ST-MARS, LightGBM, ST-KAN) sepakat tentang arah efek dan lokasi perubahan kemiringan.
- `dmi_lag1`: berombak di tengah rentang (194 sampai 220 mm), lalu turun tajam di atas 0,5 sampai sekitar 125 mm pada DMI 0,97. Penurunan tajam di ujung ini didukung sedikit bulan IOD positif kuat, sama seperti tangga SHAP di NB 04.
- `y_lag1`: naik cepat dari 0 ke sekitar 150 mm lalu mendatar, mirip knot ST-MARS di 118,7 mm. Gelombang di atas 400 mm kemungkinan derau.
- `S_queen_lag1`: tidak monoton. Naik sampai sekitar 80 mm, turun sampai sekitar 560 mm, lalu naik lagi. Bentuk ini sulit dijelaskan secara fisis. Penyebabnya, `S_queen_lag1` sangat berkorelasi dengan `y_lag1` dan spatial lag lain, sedangkan efek parsial menahan fitur-fitur itu di rata-rata, kombinasi yang jarang terjadi di data. Kurva spatial lag dari ST-KAN sebaiknya tidak ditafsirkan.

## Rujukan

- Liu, Z., Wang, Y., Vaidya, S., Ruehle, F., Halverson, J., Soljačić, M., Hou, T. Y., & Tegmark, M. (2024). KAN: Kolmogorov-Arnold networks. *arXiv:2404.19756*. Diterima di ICLR 2025. https://arxiv.org/abs/2404.19756
