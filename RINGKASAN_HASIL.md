# Ringkasan hasil dan metode final

Data: 44 grid MERRA-2 Jawa dan Madura, curah hujan bulanan Januari 2000 sampai Desember 2025. Train 2000 sampai 2019 (10.032 baris), val 2020 sampai 2022 (1.584 baris, La Niña), test 2023 sampai 2025 (1.584 baris, termasuk El Niño Mei 2023 sampai April 2024). Semua angka di bawah dalam mm/bulan dan diambil dari `results/tables/metrics_all_final.csv`, kecuali bila disebut lain.

## Metode final

### ST-MARS (NB 02)

ST-MARS adalah MARS (Friedman, 1991) dengan prediktor spasio-temporal: lag curah hujan sendiri, lag meteorologi lokal, indeks iklim Niño 3.4 dan DMI (lag 1 sampai 3), spatial lag $W y_{t-1}$, serta koordinat dan elevasi. Konfigurasi terpilih di val:

| Parameter | Nilai | Alasan |
|---|---|---|
| `degree` | 1 (aditif) | Interaksi (`degree` 2) tidak memperbaiki val |
| Target | anomali, $y - \text{klimatologi}_{\text{grid,bulan}}$ | MARS tidak perlu membentuk musim dari *hinge*; prediksi dikembalikan dengan menambah klimatologi |
| `minspan` = `endspan` | 528 (= 44 grid × 12 bulan) | Niño 3.4 dan DMI bernilai sama di 44 grid. Dengan nilai bawaan, MARS menaruh knot di ujung rentang yang hanya didukung 1 sampai 2 bulan ekstrem, dengan koefisien sampai 1.737 |
| `nprune` | 18 basis | Dipilih di val, bukan hanya GCV |
| W | Queen | Seri dengan kNN4, karena spatial lag tidak terpilih |

Knot utama: `nino34_lag1` di −0,31 (kemiringan −30 mm per unit di bawah knot, −61 di atas), `y_lag1` di 118,7 mm, `RH2M_lag1` di 81,9%, `T2M_lag1` di 27,5 °C, dan elevasi 141 m.

### Conformalized ST-MARS dengan ACP (NB 07)

Interval 90% di sekitar prediksi ST-MARS. Skor kalibrasi berupa galat absolut val ditambah galat test yang sudah terungkap. Tingkat signifikansi diperbarui per grid setiap bulan dengan $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \text{err}_t)$, γ = 0,01 (Gibbs dan Candès, 2021; Zaffran dkk., 2022).

Varian ternormalisasi (ACP-n) membagi setiap skor dengan simpangan baku curah hujan train grid itu (`sd_train`), lalu mengalikan kembali kuantilnya dengan skala yang sama. Lebar interval jadi mengikuti variabilitas setiap grid. Skala ini dihitung dari train saja dan sama untuk ke-12 model.

### Hybrid ST-MARS + Residual LightGBM (NB 05)

LightGBM kecil (kedalaman 3, 80 pohon) memodelkan residual train ST-MARS. Fiturnya semua prediktor ditambah prediksi ST-MARS itu sendiri.

## Hasil utama (test 2023 sampai 2025)

| Model | RMSE | SS | F1 kering | F1 basah | DM p vs ST-MARS | RMSE El Niño | PICP ACP | MPIW ACP | Winkler ACP | PICP ACP-n | Winkler ACP-n |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ST-MARS | 97,13 | 0,213 | 0,289 | 0,543 | | 96,17 | 0,898 | 268,2 | 414,3 | 0,899 | 411,0 |
| MARS-TMC | 97,34 | 0,210 | 0,390 | 0,544 | 0,722 | 96,55 | 0,900 | 268,7 | 415,1 | 0,902 | 410,9 |
| Hybrid ST-MARS + LGBM | 97,84 | 0,202 | 0,521 | 0,552 | 0,694 | 93,03 | 0,883 | 269,2 | 417,3 | 0,888 | 410,9 |
| ST-Ridge | 97,84 | 0,202 | 0,242 | 0,530 | 0,624 | 94,18 | 0,894 | 271,9 | 420,3 | 0,896 | 415,4 |
| SETAR-Forest | 98,25 | 0,195 | 0,239 | 0,528 | 0,485 | 95,17 | 0,893 | 272,0 | 423,8 | 0,891 | 420,4 |
| SETAR-Tree | 98,86 | 0,185 | 0,242 | 0,528 | 0,282 | 95,14 | 0,890 | 274,1 | 424,9 | 0,889 | 420,6 |
| MARS-TM | 99,63 | 0,172 | 0,122 | 0,562 | 0,031 | 96,50 | 0,890 | 273,6 | 416,4 | 0,893 | 413,3 |
| ST-KAN | 101,43 | 0,142 | 0,526 | 0,563 | 0,062 | 99,39 | 0,883 | 274,2 | 425,3 | 0,886 | 422,1 |
| LightGBM | 103,15 | 0,113 | 0,638 | 0,514 | 0,075 | 95,29 | 0,883 | 279,2 | 425,0 | 0,883 | 419,9 |
| MARS-T | 103,98 | 0,098 | 0,321 | 0,498 | 0,024 | 97,53 | 0,891 | 277,1 | 437,5 | 0,889 | 433,8 |
| Klimatologi | 109,49 | 0 | 0 | 0,400 | 0,015 | 100,27 | 0,899 | 312,2 | 464,5 | 0,902 | 461,8 |
| SNaive | 143,54 | −0,719 | 0,120 | 0,468 | 0,001 | 165,36 | 0,896 | 403,1 | 581,8 | 0,895 | 573,8 |

SS adalah *Skill Score* terhadap klimatologi. DM p adalah nilai $p$ uji Diebold-Mariano dengan koreksi Harvey dkk. pada 36 bulan test. ACP-n adalah ACP ternormalisasi per grid.

## Jawaban RQ secara singkat

- RQ1. Pada ablation utama, variabel meteorologi dan indeks iklim menurunkan RMSE secara nyata (MARS-T 104,0 menjadi MARS-TMC 97,3), sedangkan komponen spasial hanya menambah 0,2 mm dan tidak signifikan (p = 0,72). Namun MARS-TMC memakai target `raw`, sedangkan tahap lain memakai `anom`. Bila target dikunci `anom`, hasilnya: meteorologi lokal −4,35 mm (p = 0,11), indeks iklim −0,51 mm (p = 0,62), dan tahap spasial −1,99 mm (p = 0,025). Satu-satunya fitur spasial yang terpilih adalah elevasi. Spatial lag tidak pernah terpilih, karena informasi tetangga sudah terbawa lewat `y_lag1` dan klimatologi grid.
- RQ2. ST-MARS punya RMSE terkecil, tetapi setara secara statistik dengan ST-Ridge, MARS-TMC, Hybrid, dan kedua SETAR. SETAR-Tree menjadi model linear satu daun. Uji Terasvirta mendukung hal ini: setelah koreksi Benjamini-Hochberg, hanya 6 dari 44 grid yang menolak linearitas rata-rata. Model lentur (LightGBM, ST-KAN) kalah dalam RMSE, tetapi jauh lebih baik mendeteksi bulan kering. Pada El Niño, Hybrid paling akurat (93,0).
- RQ3. ACP memberi cakupan 0,898 (El Niño 0,917) dengan interval tersempit (268 mm). ACP ternormalisasi mempertahankan cakupan (0,899) dan lebar (267,8 mm), memperbaiki Winkler (414,3 menjadi 411,0), dan menaikkan cakupan grid terburuk dari 0,72 ke 0,83. Cakupan tetap tidak terjaga per bulan (0,34 sampai 0,36 pada Mei 2025, kemarau basah), karena seluruh Jawa meleset bersamaan.
- RQ4. Knot ST-MARS untuk Niño 3.4 (−0,31), titik balik SHAP LightGBM, dan dataran kurva ST-KAN jatuh di lokasi yang sama, sekitar −0,3.

Penjelasan lengkap ada di `notebooks/07_conformal_acp_and_final_evaluation.md` bagian 8 dan 9.

## Perbaikan Gelombang 1 dari laporan audit

| No. | Saran laporan | Yang dikerjakan | Hasil |
|---:|---|---|---|
| 1 | ACP ternormalisasi per grid di NB 07 | Metode `acp_norm` untuk ke-12 model, sensitivitas γ, dan perbandingan lima skala normalisasi | Winkler turun untuk ke-12 model. ST-MARS: cakupan grid terburuk 0,72 menjadi 0,83, SD cakupan antargrid 0,056 menjadi 0,041, J09/J13/J16 0,750 menjadi 0,843 |
| 2 | Audit anomali 2015 Jawa Barat selatan terhadap CHIRPS | CHIRPS v2.0 diunduh per sel (`scripts/04_unduh_chirps_jawa.py`), dibandingkan di NB 00. Sensitivitas ST-MARS di NB 02 | Lompatan 2015 hanya ada di MERRA-2. Rasio J09/J13/J16 terhadap grid lain naik dari 1,22 ke 1,74 di MERRA-2, tetap 1,26 ke 1,29 di CHIRPS. J43 Banyuwangi juga melompat (1,80 kali). Prediktor `post2015`, train 2015 sampai 2019, dan klimatologi 2015 sampai 2019 tidak memperbaiki RMSE test |
| 3a | Rumus HLN pada uji DM | Varians ddof 0 dikali $\sqrt{(T-1)/T}$ | Versi lama justru terlalu kecil 1,4% (laporan menyebut terlalu besar). Nilai $p$ turun paling banyak 0,007, kesimpulan tidak berubah |
| 3b | Ablation kontrol dengan target dikunci `anom` | `ablation_anom_control.csv` dengan uji DM antartahap | Lihat RQ1: efek indeks iklim kecil, efek tahap spasial berasal dari elevasi |
| 3c | Uji Terasvirta/BDS | Per grid pada anomali train dan versi terstandar per bulan, koreksi Benjamini-Hochberg | Terasvirta: 6 dari 44 grid menolak linearitas. BDS: 29 sampai 30 grid menolak iid, 21 setelah distandarkan |
| 3d | Lengkapi penanda `[RUJUKAN DIPERLUKAN]` | Moran (1950), Hoerl dan Kennard (1970), Ke dkk. (2017), Lundberg dan Lee (2017), Lundberg dkk. (2020), Liu dkk. (2024), Diebold dan Mariano (1995), Harvey dkk. (1997), ditambah rujukan baru untuk uji dan data | Semua diverifikasi; tidak ada penanda yang tersisa di MD notebook |

Prediksi titik semua model tidak berubah. Hash berkas fitur, prediksi, dan metrik per model sama dengan versi sebelumnya.

## Penyimpangan dari Plan dan PRD

| No. | Plan/PRD | Yang dikerjakan | Alasan |
|---:|---|---|---|
| 1 | 27 prediktor | Ditambah `clim_train` (rata-rata train per grid dan bulan) | Dipakai untuk target anomali dan sebagai fitur. Versi *leave-one-year-out* sempat dicoba, tetapi menghasilkan koefisien negatif palsu (−65,8 di Ridge) sehingga dibatalkan |
| 2 | Target mentah | Target `raw`, `sqrt`, `log1p`, `anom` dipilih di val | ST-MARS memilih `anom`. Ablation kontrol dengan target dikunci `anom` ditambahkan agar efek fitur tidak tercampur efek target |
| 3 | `earth` bawaan | `minspan` = `endspan` = 528 ikut di grid tuning | Mencegah knot di ujung indeks iklim (lihat tabel metode) |
| 4 | Agregasi SETAR-Forest bawaan (rata-rata) | Median antarpohon | Rata-rata meledak pada 4 dari 6 konfigurasi di val. Varian rata-rata terbaik di val mencapai RMSE test 992 mm |
| 5 | Hybrid memakai fitur spasial dan lokal | Ditambah prediksi ST-MARS sebagai fitur | Residual LightGBM dapat menyesuaikan koreksi menurut besarnya prediksi |
| 6 | Moran's I kNN4 0,7764 (Agustus 0,9075) | 0,7749 (Agustus 0,9029) | Perbedaan pemecahan seri jarak tetangga; Queen dan IDW sama persis |
| 7 | ACP untuk 5 model | Split conformal, ACP, dan ACP ternormalisasi untuk 12 model | Perbandingan lebih lengkap |
| 8 | Uji Terasvirta/BDS dan ACF/PACF di Jalur A | Terasvirta dan BDS dikerjakan di NB 02. ACF/PACF belum | Lag 1, 2, 3, dan 12 dipilih dari Plan; orde AR pilihan AIC di NB 02 (umumnya 1 sampai 3) konsisten dengan lag 1 sampai 3 |
| 9 | Python 3.14 di PRD | Python 3.12 | Paket `torch`, `lightgbm`, dan `shap` belum tersedia untuk 3.14 |
| 10 | Teori di dalam notebook (PRD §4) | Teori di MD pendamping | Atas permintaan, agar notebook ringkas |
| 11 | Hanya data MERRA-2 | CHIRPS v2.0 dipakai sebagai pembanding audit di NB 00 | Memeriksa homogenitas data; CHIRPS tidak masuk ke model |

## Keterbatasan dan bahan diskusi

1. Keunggulan ST-MARS atas model linear tidak signifikan. Dengan 36 bulan test, uji DM hanya kuat untuk selisih yang besar. Apakah narasi paper menekankan "setara dengan model linear, tetapi dapat ditafsirkan lewat knot"?
2. ST-MARS tidak lebih baik dari ST-Ridge di val (105,5 vs 103,6), hanya di test. Pemilihan model murni dari val akan memilih Ridge. Hal serupa muncul di uji sensitivitas 2015: model yang dilatih pada 2015 sampai 2019 terbaik di val (98,9) tetapi lebih buruk di test (100,3). Val 2020 sampai 2022 yang basah tidak netral.
3. Data MERRA-2 tidak homogen. Sejak 2015 rata-rata Jawa naik 28% di MERRA-2 tetapi hanya 8% di CHIRPS, dan empat sel (J09, J13, J16, J43) melonjak sekitar 1,8 kali. Di tiga sel Jawa Barat selatan, ST-MARS bias +42 mm dan RMSE-nya 155 mm. Perlu didiskusikan apakah sel-sel ini dikeluarkan, dikoreksi, atau dilaporkan apa adanya.
4. Residual Moran's I sekitar 0,6 untuk semua model. Galat terbesar terjadi ketika seluruh Jawa meleset bersamaan (Desember 2023, Mei 2025), dan tidak ada fitur yang memperingatkan kejadian itu sebulan sebelumnya. Normalisasi per grid tidak membantu bulan-bulan ini.
5. Skala ACP ternormalisasi dipilih mengikuti laporan audit yang sudah melihat hasil test. Skala ini sederhana dan hanya memakai train, tetapi pilihannya tidak sepenuhnya buta terhadap test.
6. ST-KAN memakai grid spline tetap di [−3, 3] tanpa pembaruan grid seperti KAN asli. Hasilnya mungkin sedikit di bawah potensi penuh KAN.
