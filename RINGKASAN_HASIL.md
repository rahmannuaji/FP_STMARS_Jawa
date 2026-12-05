# Ringkasan hasil dan metode final

Data: 44 grid MERRA-2 Jawa dan Madura, curah hujan bulanan Januari 2000 sampai Desember 2025. Train 2000 sampai 2019 (10.032 baris), val 2020 sampai 2022 (1.584 baris, La Niña), test 2023 sampai 2025 (1.584 baris, termasuk El Niño Mei 2023 sampai April 2024). Semua angka di bawah dalam mm/bulan dan diambil dari `results/tables/metrics_all_final.csv`.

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

### Hybrid ST-MARS + Residual LightGBM (NB 05)

LightGBM kecil (kedalaman 3, 80 pohon) memodelkan residual train ST-MARS. Fiturnya semua prediktor ditambah prediksi ST-MARS itu sendiri.

## Hasil utama (test 2023 sampai 2025)

| Model | RMSE | SS | F1 kering | F1 basah | DM p vs ST-MARS | RMSE El Niño | PICP ACP | MPIW ACP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ST-MARS | 97,13 | 0,213 | 0,289 | 0,543 | | 96,17 | 0,898 | 268 |
| MARS-TMC | 97,34 | 0,210 | 0,390 | 0,544 | 0,73 | 96,55 | 0,900 | 269 |
| Hybrid ST-MARS + LGBM | 97,84 | 0,202 | 0,521 | 0,552 | 0,70 | 93,03 | 0,883 | 269 |
| ST-Ridge | 97,84 | 0,202 | 0,242 | 0,530 | 0,63 | 94,18 | 0,894 | 272 |
| SETAR-Forest | 98,25 | 0,195 | 0,239 | 0,528 | 0,49 | 95,17 | 0,893 | 272 |
| SETAR-Tree | 98,86 | 0,185 | 0,242 | 0,528 | 0,29 | 95,14 | 0,890 | 274 |
| MARS-TM | 99,63 | 0,172 | 0,122 | 0,562 | 0,03 | 96,50 | 0,890 | 274 |
| ST-KAN | 101,43 | 0,142 | 0,526 | 0,563 | 0,07 | 99,39 | 0,883 | 274 |
| LightGBM | 103,15 | 0,113 | 0,638 | 0,514 | 0,08 | 95,29 | 0,883 | 279 |
| MARS-T | 103,98 | 0,098 | 0,321 | 0,498 | 0,03 | 97,53 | 0,891 | 277 |
| Klimatologi | 109,49 | 0 | 0 | 0,400 | 0,02 | 100,27 | 0,899 | 312 |
| SNaive | 143,54 | −0,719 | 0,120 | 0,468 | 0,001 | 165,36 | 0,896 | 403 |

SS adalah *Skill Score* terhadap klimatologi. DM p adalah nilai $p$ uji Diebold-Mariano dengan koreksi Harvey dkk. pada 36 bulan test.

## Jawaban RQ secara singkat

- RQ1. Variabel meteorologi dan indeks iklim menurunkan RMSE secara nyata (MARS-T 104,0 menjadi MARS-TMC 97,3). Komponen spasial hanya menambah 0,2 mm dan tidak signifikan (p = 0,73). Spatial lag tidak pernah terpilih, karena informasi tetangga sudah terbawa lewat `y_lag1` dan klimatologi grid.
- RQ2. ST-MARS punya RMSE terkecil, tetapi setara secara statistik dengan ST-Ridge, MARS-TMC, Hybrid, dan kedua SETAR. SETAR-Tree menjadi model linear satu daun. Model lentur (LightGBM, ST-KAN) kalah dalam RMSE, tetapi jauh lebih baik mendeteksi bulan kering. Pada El Niño, Hybrid paling akurat (93,0).
- RQ3. ACP memberi cakupan 0,898 (El Niño 0,917) dengan interval tersempit (268 mm). Cakupan terjaga secara rata-rata, tetapi tidak per bulan (0,36 pada Mei 2025, kemarau basah) dan tidak per lokasi (0,72 di Garut selatan).
- RQ4. Knot ST-MARS untuk Niño 3.4 (−0,31), titik balik SHAP LightGBM, dan dataran kurva ST-KAN jatuh di lokasi yang sama, sekitar −0,3.

Penjelasan lengkap ada di `notebooks/07_conformal_acp_and_final_evaluation.md` bagian 8 dan 9.

## Penyimpangan dari Plan dan PRD

| No. | Plan/PRD | Yang dikerjakan | Alasan |
|---:|---|---|---|
| 1 | 27 prediktor | Ditambah `clim_train` (rata-rata train per grid dan bulan) | Dipakai untuk target anomali dan sebagai fitur. Versi *leave-one-year-out* sempat dicoba, tetapi menghasilkan koefisien negatif palsu (−65,8 di Ridge) sehingga dibatalkan |
| 2 | Target mentah | Target `raw`, `sqrt`, `log1p`, `anom` dipilih di val | ST-MARS memilih `anom` |
| 3 | `earth` bawaan | `minspan` = `endspan` = 528 ikut di grid tuning | Mencegah knot di ujung indeks iklim (lihat tabel metode) |
| 4 | Agregasi SETAR-Forest bawaan (rata-rata) | Median antarpohon | Rata-rata meledak pada 4 dari 6 konfigurasi di val. Varian rata-rata terbaik di val mencapai RMSE test 992 mm |
| 5 | Hybrid memakai fitur spasial dan lokal | Ditambah prediksi ST-MARS sebagai fitur | Residual LightGBM dapat menyesuaikan koreksi menurut besarnya prediksi |
| 6 | Moran's I kNN4 0,7764 (Agustus 0,9075) | 0,7749 (Agustus 0,9029) | Perbedaan pemecahan seri jarak tetangga; Queen dan IDW sama persis |
| 7 | ACP untuk 5 model | ACP dan split conformal untuk 12 model | Perbandingan lebih lengkap |
| 8 | Uji Terasvirta/BDS dan ACF/PACF di Jalur A | Belum dikerjakan | PRD tidak mewajibkan. Hasil SETAR-Tree (uji linearitas tidak pernah menolak) memberi bukti tidak langsung bahwa nonlinearitas lemah |
| 9 | Python 3.14 di PRD | Python 3.12 | Paket `torch`, `lightgbm`, dan `shap` belum tersedia untuk 3.14 |
| 10 | Teori di dalam notebook (PRD §4) | Teori di MD pendamping | Atas permintaan, agar notebook ringkas |

## Keterbatasan dan bahan diskusi

1. Keunggulan ST-MARS atas model linear tidak signifikan. Dengan 36 bulan test, uji DM hanya kuat untuk selisih yang besar. Apakah narasi paper menekankan "setara dengan model linear, tetapi dapat ditafsirkan lewat knot"?
2. ST-MARS tidak lebih baik dari ST-Ridge di val (105,5 vs 103,6), hanya di test. Pemilihan model murni dari val akan memilih Ridge.
3. Residual Moran's I sekitar 0,6 untuk semua model. Galat terbesar terjadi ketika seluruh Jawa meleset bersamaan (Desember 2023, Mei 2025), dan tidak ada fitur yang memperingatkan kejadian itu sebulan sebelumnya.
4. Cakupan conformal tidak merata antarlokasi. Conformal per kelompok grid (Mondrian) atau skor yang dinormalisasi per grid adalah perbaikan berikutnya yang paling jelas.
5. ST-KAN memakai grid spline tetap di [−3, 3] tanpa pembaruan grid seperti KAN asli. Hasilnya mungkin sedikit di bawah potensi penuh KAN.
