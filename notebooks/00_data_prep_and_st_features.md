# NB 00: Persiapan data dan fitur spasio-temporal

Pendamping `00_data_prep_and_st_features.ipynb`. Notebook hanya berisi kode; tujuan, teori, algoritma, dan cara membaca output dijelaskan di berkas ini. Nomor bagian mengikuti kerangka 8 bagian PRD §4.

## 1. Tujuan dan posisi di pipeline

NB 00 menjadi fondasi bagi tujuh notebook berikutnya. Notebook ini membaca data panel 44 sel grid MERRA-2 Jawa dan Madura (Januari 2000 sampai Desember 2025), lalu menghasilkan satu berkas fitur yang dipakai bersama oleh semua model. Karena berkas fiturnya sama, perbedaan kinerja antarmodel berasal dari metodenya.

| | Berkas |
|---|---|
| Masukan | `data_mentah/rainfall_jawa_grid_2000_2025.csv` (13.728 baris, 22 kolom); untuk audit saja: `data_mentah/chirps_jawa_grid_2000_2025.csv` |
| Keluaran | `data_fitur/dataset_st_features.csv`, `data_fitur/W_queen.csv`, `W_knn4.csv`, `W_idw.csv`, `data_fitur/train_quantiles_per_grid.csv` |
| Keluaran pendukung | `results/tables/morans_i_nb00.csv`, `results/tables/audit_2015_merra2_chirps.csv`, `results/figures/nb00_morans_i_bulanan.png`, `nb00_audit_2015_merra2_chirps.png` |

Uji Moran's I di notebook ini menjadi dasar empiris pemakaian *spatial lag* pada ST-MARS (RQ1). Ambang P15 dan P85 dari data `train` dipakai untuk metrik deteksi kejadian kering dan basah di NB 01 sampai NB 07.

## 2. Landasan teori dan formulasi

### 2.1 Panel spasio-temporal

Curah hujan bulanan ditulis $y_{i,t}$ (mm/bulan) untuk sel grid $i = 1, \dots, 44$ dan bulan $t = 1, \dots, 312$. Semua prediktor untuk $y_{i,t}$ hanya memakai informasi sampai bulan $t-1$. Syarat ini membuat setiap model dapat dipakai untuk peramalan satu bulan ke depan secara jujur.

### 2.2 Matriks bobot spasial

Tiga skema ketetanggaan disusun dari posisi sel grid (`grid_row`, `grid_col`) dan koordinat pusat sel (`lat`, `lon`):

1. Queen contiguity: $w^*_{ij} = 1$ jika $\max(|r_i - r_j|, |c_i - c_j|) = 1$, yaitu kedua sel bersinggungan sisi atau sudut. Jumlah tetangga per sel berkisar 1 sampai 8.
2. kNN4: $w^*_{ij} = 1$ untuk empat sel terdekat menurut jarak Haversine, selain itu 0.
3. IDW: $w^*_{ij} = 1/d_{ij}$ untuk semua $j \neq i$, dengan $d_{ij}$ jarak Haversine dalam km.

Jarak Haversine dipakai karena koordinat berupa derajat lintang dan bujur:

$$d_{ij} = 2R \arcsin \sqrt{\sin^2\!\left(\tfrac{\phi_i - \phi_j}{2}\right) + \cos\phi_i \cos\phi_j \sin^2\!\left(\tfrac{\lambda_i - \lambda_j}{2}\right)}, \qquad R = 6371 \text{ km}.$$

Ketiga matriks distandarkan per baris agar setiap baris berjumlah satu, dengan diagonal nol:

$$w_{ij} = \frac{w^*_{ij}}{\sum_{k} w^*_{ik}}, \qquad \sum_j w_{ij} = 1.$$

### 2.3 Spatial lag

Spatial lag adalah rata-rata tertimbang curah hujan tetangga pada bulan sebelumnya:

$$S_{i,t-k} = \sum_{j \neq i} w_{ij}\, y_{j,t-k}, \qquad k \in \{1, 2\}.$$

Karena $W$ distandarkan per baris, $S_{i,t-k}$ bersatuan mm/bulan dan dapat dibaca langsung sebagai "hujan rata-rata di sekitar sel $i$, $k$ bulan lalu". Notebook membentuk `S_queen_lag1`, `S_queen_lag2`, `S_knn4_lag1`, dan `S_idw_lag1`. Pemilihan skema $W$ terbaik dilakukan di NB 02 memakai data `val`.

### 2.4 Global Moran's I dan uji permutasi

Moran's I mengukur kemiripan nilai antarsel yang bertetangga:

$$I = \frac{n}{\sum_i \sum_j w_{ij}} \cdot \frac{\sum_i \sum_j w_{ij} z_i z_j}{\sum_i z_i^2}, \qquad z_i = y_i - \bar{y}.$$

Nilai $I$ mendekati 1 berarti sel bertetangga cenderung bernilai serupa; nilai sekitar $-1/(n-1) \approx -0{,}023$ berarti tidak ada pola spasial (Moran, 1950).

Signifikansi diuji dengan permutasi Monte Carlo. Nilai curah hujan diacak antarsel sebanyak $R = 9999$ kali, $I^*$ dihitung untuk setiap acakan, lalu

$$p = \frac{1 + \#\{I^* \ge I\}}{R + 1}.$$

Nilai $p$ terkecil yang dapat dicapai adalah $1/10000 = 0{,}0001$.

### 2.5 Fitur lain

- Lag temporal: $y_{i,t-1}$, $y_{i,t-2}$, $y_{i,t-3}$, $y_{i,t-12}$, serta rata-rata dan simpangan baku bergerak dari $y_{i,t-1}$ sampai $y_{i,t-3}$.
- Meteorologi lokal pada $t-1$: `T2M`, `RH2M`, `PS`, `WS10M`, dan komponen angin $u = \text{WS10M}\sin\theta$, $v = \text{WS10M}\cos\theta$, dengan $\theta$ = `WD10M` dalam radian. Rumus ini mengikuti Plan §5. Arah angin MERRA-2 menyatakan asal angin, sehingga $u > 0$ berarti angin dari timur (angin timuran) dan $v > 0$ berarti angin dari utara. Konvensi meteorologi baku memakai tanda negatif; perbedaan tanda ini tidak mengubah kecocokan model, tetapi perlu diingat saat menafsirkan *knot* atau nilai SHAP.
- Indeks iklim: `nino34` dan `dmi` pada lag 1, 2, dan 3 bulan.
- Statis dan musiman: `lat`, `lon`, `elevation_m`, $\sin(2\pi m/12)$, dan $\cos(2\pi m/12)$ dengan $m$ nomor bulan.
- Klimatologi train `clim_train` $= \bar{y}^{\text{train}}_{i,m}$, rata-rata curah hujan grid $i$ pada bulan kalender $m$ selama 2000 sampai 2019. Kolom ini tambahan di luar PRD §2.3. Nilainya konstan untuk setiap pasangan grid-bulan, sehingga tidak membawa informasi y tahun tertentu, dan setara dengan efek tetap grid × bulan yang diestimasi dari train. Kolom ini dipakai sebagai prediktor dan sebagai acuan target anomali di NB 01 dan NB 02. Versi *leave-one-year-out* sempat dicoba untuk baris train, tetapi ditolak: di dalam satu grup grid-bulan nilainya berkorelasi negatif sempurna dengan y tahun itu, sehingga koefisien Ridge untuk klimatologi berbalik tanda menjadi −65,8.

### 2.6 Asumsi dan keterbatasan

- Queen contiguity memperlakukan sel di tepi pantai yang hanya punya satu tetangga sama dengan sel di tengah pulau. Standardisasi baris membuat lag sel tepi bergantung pada satu sel saja.
- kNN4 bergantung pada cara memecah jarak yang sama besar. Grid MERRA-2 berjarak tetap ($0{,}5^\circ \times 0{,}625^\circ$), sehingga beberapa sel punya tetangga kelima yang sama jauhnya dengan tetangga keempat.
- IDW menimbang semua 43 sel lain. Pengaruh tetangga dekat menjadi encer, dan hal ini tampak dari Moran's I IDW yang jauh lebih rendah.
- Simpangan baku bergerak dihitung dari tiga nilai saja, sehingga tidak stabil.
- Moran's I di notebook ini bersifat deskriptif dan dihitung dari seluruh periode 2000 sampai 2025. Nilainya tidak masuk ke model mana pun, sehingga tidak menimbulkan *leakage*.

### 2.7 Audit homogenitas data terhadap CHIRPS

Deret curah hujan dari reanalisis dapat memuat lompatan buatan ketika sistem asimilasi atau koreksinya berubah. Lompatan seperti ini sulit dibedakan dari perubahan iklim bila hanya satu sumber data yang diperiksa. Karena itu, deret MERRA-2 (kolom `PRECTOTCORR`; Gelaro dkk., 2017) dibandingkan dengan CHIRPS v2.0, produk curah hujan 0,05° yang memadukan citra inframerah satelit dengan data pos hujan (Funk dkk., 2015).

CHIRPS diunduh oleh `scripts/04_unduh_chirps_jawa.py`. Skrip ini membaca jendela Jawa dari berkas COG bulanan, lalu merata-ratakan piksel darat di dalam kotak setiap sel MERRA-2 ($0{,}5^\circ 	imes 0{,}625^\circ$, 40 sampai 120 piksel per sel). Hasilnya disimpan di `data_mentah/chirps_jawa_grid_2000_2025.csv`. Notebook hanya membaca CSV ini, sehingga NB 00 tetap dapat dijalankan tanpa internet.

Ukuran yang dipakai adalah rasio era, yaitu rata-rata 2015 sampai 2025 dibagi rata-rata 2000 sampai 2014 untuk setiap sel, serta rasio tahunan kelompok J09, J13, dan J16 terhadap rata-rata 41 sel lain. Bila sebuah lompatan muncul di MERRA-2 tetapi tidak di CHIRPS, lompatan itu lebih mungkin berasal dari data daripada dari iklim. CHIRPS bukan kebenaran mutlak. Produk ini dipakai sebagai pembanding independen, bukan sebagai pengganti target. Audit ini tidak mengubah `dataset_st_features.csv`.

## 3. Algoritma

1. Baca data mentah, urutkan per `grid_id` lalu `date`. Pastikan 13.728 baris, tanpa nilai kosong, 312 bulan per sel, dan rentang tahun tiap `split` sesuai kesepakatan (train 2000 sampai 2019, val 2020 sampai 2022, test 2023 sampai 2025).
2. Hitung matriks jarak Haversine $44 \times 44$, susun $W^*$ Queen, kNN4, dan IDW, lalu standarkan per baris.
3. Untuk setiap sel, geser curah hujan 1, 2, 3, dan 12 bulan; hitung rata-rata dan simpangan baku bergerak dari nilai yang sudah digeser satu bulan.
4. Bentuk matriks $Y$ berukuran bulan × sel, hitung $S_t = W y_t$ untuk semua bulan, geser $k$ bulan, lalu gabungkan kembali ke panel.
5. Hitung $u$ dan $v$, lalu geser semua variabel meteorologi satu bulan dan indeks iklim satu sampai tiga bulan. Tambahkan `clim_train` dari rata-rata train per grid-bulan.
6. Buang tahun 2000 karena `y_lag12` belum tersedia. Pastikan tidak ada nilai kosong dan jumlah baris menjadi 10.032 (train), 1.584 (val), dan 1.584 (test).
7. Uji *leakage*: tambahkan 999 ke semua variabel bulan Januari 2023, susun ulang fitur, lalu pastikan prediktor Januari 2023 tidak berubah sedangkan prediktor Februari 2023 ikut berubah.
8. Hitung P15, P85, rata-rata, dan simpangan baku per sel dari baris `train` saja.
9. Hitung Moran's I untuk setiap bulan dan setiap $W$, ditambah uji permutasi pada pola rata-rata 26 tahun dan pola rata-rata Agustus.
10. Gabungkan data mentah dengan CHIRPS per sel dan bulan, lalu hitung rasio era per sel, rasio tahunan J09, J13, dan J16 terhadap 41 sel lain, selisih RH2M antar-era, dan korelasi bulanan kedua sumber.
11. Ekspor semua berkas, baca ulang `dataset_st_features.csv`, dan pastikan isinya sama dengan objek di memori.

## 8. Panduan membaca output

### Berkas fitur

`dataset_st_features.csv` berukuran 13.200 × 38: 10 kolom identitas dan target, 27 prediktor sesuai PRD §2.3, ditambah `clim_train`. Sel `feat.shape` dan baris terakhir sel ekspor harus menampilkan `(13200, 38)`.

### Matriks W

Sel W menampilkan jumlah tetangga minimum dan maksimum per sel: Queen (1, 8), kNN4 (4, 4), dan IDW (43, 43). Berkas `W_*.csv` memakai `grid_id` sebagai nama baris dan kolom.

### Uji leakage

Keluaran yang benar: `Prediktor bulan t tidak berubah: True | bulan t+1 ikut berubah: True`. Nilai `True` yang kedua menunjukkan uji ini peka; perubahan data memang terbawa ke bulan berikutnya.

### Ambang train per sel

Median P15 sekitar 22 mm/bulan dan median P85 sekitar 304 mm/bulan. P15 terendah 3,1 mm/bulan, sedangkan P85 tertinggi mencapai 407 mm/bulan. Rentang yang lebar ini menjadi alasan ambang ekstrem dihitung untuk setiap sel.

### Moran's I

Tabel `results/tables/morans_i_nb00.csv`:

| W | I rata-rata bulanan | I pola 26 tahun | I pola Agustus | p permutasi |
|---|---:|---:|---:|---:|
| Queen | 0,7041 | 0,7324 | 0,9040 | 0,0001 |
| kNN4 | 0,7269 | 0,7749 | 0,9029 | 0,0001 |
| IDW | 0,2878 | 0,3369 | 0,4767 | 0,0001 |

Kolom "pola 26 tahun" dan "pola Agustus" adalah Moran's I dari rata-rata curah hujan tiap sel. Angka Queen dan IDW sama dengan Plan §3. kNN4 sedikit berbeda (Plan 0,7764 dan 0,9075) karena cara memecah jarak yang sama besar. Selisih 0,0015 sampai 0,005 ini tidak mengubah kesimpulan. Ketiga skema signifikan pada $p = 0{,}0001$, dan 311 dari 312 bulan (99,7%) mempunyai I positif. Curah hujan Jawa jelas berautokorelasi spasial, sehingga spatial lag layak masuk ST-MARS. Pola Agustus (puncak kemarau) paling kuat: kekeringan cenderung terjadi serentak di sel yang berdekatan.

### Grafik Moran's I bulanan

Berkas `nb00_morans_i_bulanan.png` Grafik menampilkan rata-rata bergerak 12 bulan dari Moran's I bulanan, dengan garis putus-putus pada awal `val` (2020) dan awal `test` (2023). Dua hal perlu diperhatikan:

1. Sekitar 2015 terjadi penurunan tingkat: Queen dan kNN4 turun dari kisaran 0,75 sampai 0,85 ke kisaran 0,55 sampai 0,70 dan tidak kembali. Audit di bagian berikut menunjukkan penyebabnya ada di data MERRA-2: sejak 2015 beberapa sel melonjak jauh di atas tetangganya, sehingga kemiripan antarsel berkurang.
2. Periode `val` dan `test` berada pada tingkat rendah tersebut. Model yang mempelajari hubungan spasial dari `train` (didominasi 2001 sampai 2014) dapat menaksir terlalu tinggi bobot spatial lag di `test`. Catatan ini relevan untuk pembahasan Residual Moran's I di NB 05 dan NB 07.

### Audit pergeseran 2015: MERRA-2 vs CHIRPS (`nb00_audit_2015_merra2_chirps.png`)

Rata-rata 44 sel naik dari 167,6 menjadi 213,8 mm/bulan di MERRA-2 (+27,6%), tetapi hanya dari 209,6 menjadi 226,6 mm/bulan di CHIRPS (+8,1%). Panel kanan grafik menunjukkan polanya. Sebelum 2015, MERRA-2 sekitar 42 mm/bulan lebih rendah dari CHIRPS, sedangkan sejak 2015 kedua deret hampir berimpit. Sebagian besar kenaikan di MERRA-2 adalah perubahan tingkat dalam data itu sendiri.

Panel kiri menampilkan rasio J09, J13, dan J16 terhadap 41 sel lain:

| Era | MERRA-2 rata-rata (min sampai maks) | CHIRPS rata-rata (min sampai maks) |
|---|---|---|
| 2000 sampai 2014 | 1,22 (1,09 sampai 1,42) | 1,26 (1,08 sampai 1,53) |
| 2015 sampai 2025 | 1,74 (1,46 sampai 2,08) | 1,29 (1,09 sampai 1,64) |

Di CHIRPS rasio ini tidak berubah. Di MERRA-2 rasio melompat pada 2015 dan bertahan sampai 2025. Rasio era per sel (`audit_2015_merra2_chirps.csv`) memperlihatkan empat sel yang menonjol:

| Sel | Wilayah | Rasio era MERRA-2 | Rasio era CHIRPS | Selisih RH2M (poin %) | r bulanan MERRA-2 vs CHIRPS |
|---|---|---:|---:|---:|---:|
| J43 | Banyuwangi | 1,80 | 1,12 | +2,0 | 0,85 |
| J13 | Garut | 1,80 | 1,13 | +0,5 | 0,76 |
| J09 | Sukabumi | 1,78 | 1,11 | +0,3 | 0,69 |
| J16 | Tasikmalaya | 1,71 | 1,13 | +0,4 | 0,75 |

Rasio era CHIRPS di keempat sel ini (1,11 sampai 1,13) sama dengan sel lain. Kelembapan relatif MERRA-2 di sel yang sama hampir tidak berubah. Laporan audit menyebut tiga sel Jawa Barat selatan. Pemeriksaan per sel menambahkan J43 Banyuwangi dengan lompatan yang sama besar.

Kesimpulannya, pergeseran 2015 adalah inhomogenitas data MERRA-2, bukan rezim iklim baru. Penyebab teknisnya (misalnya perubahan sumber koreksi presipitasi) tidak diperiksa di sini dan perlu dicek pada dokumentasi produk data. Dampaknya terhadap model dibahas di NB 02 (uji sensitivitas) dan NB 07 (galat dan cakupan per kelompok sel). Target tidak dikoreksi, karena semua model dinilai terhadap MERRA-2 dan koreksi apa pun memerlukan asumsi tambahan.

## Rujukan

- Moran, P. A. P. (1950). Notes on continuous stochastic phenomena. *Biometrika, 37*(1–2), 17–23. https://doi.org/10.1093/biomet/37.1-2.17
- Funk, C., Peterson, P., Landsfeld, M., Pedreros, D., Verdin, J., Shukla, S., Husak, G., Rowland, J., Harrison, L., Hoell, A., & Michaelsen, J. (2015). The climate hazards infrared precipitation with stations: A new environmental record for monitoring extremes. *Scientific Data, 2*, 150066. https://doi.org/10.1038/sdata.2015.66
- Gelaro, R., McCarty, W., Suárez, M. J., Todling, R., Molod, A., Takacs, L., dkk. (2017). The Modern-Era Retrospective Analysis for Research and Applications, Version 2 (MERRA-2). *Journal of Climate, 30*, 5419–5454. https://doi.org/10.1175/JCLI-D-16-0758.1
