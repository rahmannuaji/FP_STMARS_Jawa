# NB 04: LightGBM dan SHAP

Pendamping `04_lightgbm_and_shap.ipynb`.

## 1. Tujuan dan posisi di pipeline

NB 04 menguji apakah model *machine learning* berbasis pohon yang fleksibel mengalahkan ST-MARS (RQ2), dan menghasilkan penjelasan SHAP untuk dibandingkan dengan knot ST-MARS (RQ4).

| | Berkas |
|---|---|
| Masukan | `data_fitur/dataset_st_features.csv`, `results/tables/knots_st_mars.csv` (garis knot di grafik) |
| Keluaran | `results/predictions/pred_lightgbm.csv`, `results/tables/metrics_lightgbm.csv` |
| Tabel pendukung | `results/tables/tuning_lightgbm.csv`, `shap_ranking_lightgbm.csv` |
| Gambar | `results/figures/nb04_shap_summary.png`, `nb04_shap_dependence.png` |

## 2. Landasan teori dan formulasi

### 2.1 Gradient boosting dan LightGBM

*Gradient boosting* membangun model sebagai jumlah $B$ pohon regresi kecil:

$$\hat{y}^{(b)} = \hat{y}^{(b-1)} + \eta\, f_b(\mathbf{x}), \qquad f_b = \arg\min_f \sum_i \left(r_i^{(b-1)} - f(\mathbf{x}_i)\right)^2,$$

dengan $r^{(b-1)} = y - \hat{y}^{(b-1)}$ residual pohon-pohon sebelumnya (untuk rugi kuadrat) dan $\eta$ laju belajar. LightGBM mempercepatnya dengan histogram (nilai fitur dikelompokkan ke *bin* sebelum mencari titik belah) dan menumbuhkan pohon per daun (*leaf-wise*): daun dengan penurunan rugi terbesar dibelah lebih dulu (Ke dkk., 2017).

Hiperparameter yang dituning:

- `num_leaves` ∈ {3, 7, 15, 31}: kompleksitas tiap pohon.
- `learning_rate` ∈ {0,03; 0,1}.
- `min_child_samples` ∈ {20, 100, 300}: jumlah observasi minimum per daun.
- Target ∈ {`raw`, `anom`}, sama seperti NB 01 dan NB 02.

Jumlah pohon dipilih dengan *early stopping* (berhenti bila RMSE val tidak membaik selama 100 pohon, maksimum 3000). Nilai tetap: `subsample` 0,8, `colsample_bytree` 0,8, seed 42, mode deterministik.

### 2.2 SHAP

Nilai Shapley membagi prediksi satu observasi menjadi kontribusi tiap fitur:

$$\hat{f}(\mathbf{x}) = \phi_0 + \sum_{j=1}^{p} \phi_j(\mathbf{x}), \qquad \phi_j = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!\,(p - |S| - 1)!}{p!} \left[f_{S \cup \{j\}}(\mathbf{x}) - f_S(\mathbf{x})\right],$$

dengan $\phi_0$ rata-rata prediksi dan $f_S$ prediksi bila hanya fitur dalam $S$ yang diketahui (Lundberg dan Lee, 2017). TreeSHAP menghitung $\phi_j$ secara eksak untuk model pohon dalam waktu polinomial (Lundberg dkk., 2020). Notebook memeriksa sifat aditivitas ini: $\phi_0 + \sum_j \phi_j$ harus sama dengan prediksi model untuk setiap baris test.

### 2.3 Asumsi dan keterbatasan

- Pohon hanya dapat membuat fungsi tangga. Di luar rentang train, prediksi menjadi datar.
- *Early stopping* memakai val, sehingga RMSE val sedikit optimistis. Hal yang sama berlaku untuk semua model yang dituning di val.
- SHAP menjelaskan model, bukan sistem fisis. Bila dua fitur berkorelasi (misalnya tiga spatial lag), kontribusinya bisa terbagi secara sembarang di antara keduanya.

## 3. Algoritma

1. Muat fitur (28 prediktor) dan periksa split.
2. Untuk 48 kombinasi grid: latih LightGBM di train dengan *early stopping* di val, kembalikan ke mm, potong $\ge 0$, lalu hitung RMSE val.
3. Latih ulang konfigurasi terbaik dan pastikan RMSE val-nya sama dengan hasil tuning.
4. Hitung metrik PRD §2.5 dengan `metrik.py`.
5. Hitung TreeSHAP di test, periksa aditivitas, lalu simpan ranking rata-rata $|\phi_j|$.
6. Buat *summary plot* dan *dependence plot* untuk `nino34_lag1`, `dmi_lag1`, dan `S_queen_lag1`, dengan knot ST-MARS sebagai garis merah.

## 8. Panduan membaca output

### Konfigurasi terpilih

Target `raw`, `num_leaves` 7, `learning_rate` 0,1, `min_child_samples` 20, dan 148 pohon, dengan RMSE val 108,24. `num_leaves` 7 berada di tengah grid (3 dan 15 lebih buruk). Model sederhana menang di sini: pohon yang lebih besar langsung *overfit*.

### Metrik

| Model | RMSE val | RMSE test | SS test | F1 kering test | F1 basah test | Residual I test |
|---|---:|---:|---:|---:|---:|---:|
| ST-Ridge | 103,6 | 97,8 | 0,202 | 0,242 | 0,530 | 0,636 |
| ST-MARS | 105,5 | 97,1 | 0,213 | 0,289 | 0,543 | 0,627 |
| LightGBM | 108,2 | 103,1 | 0,113 | 0,638 | 0,514 | 0,610 |

Hal-hal yang perlu diperhatikan:

1. LightGBM kalah akurasi rata-rata dari ST-MARS dan ST-Ridge, sekitar 6 mm di test. RMSE train-nya 50,3 mm, jauh di bawah val (108,2): model menangkap banyak pola train yang tidak berulang di val dan test.
2. Sebaliknya, LightGBM adalah model terbaik untuk mendeteksi bulan kering di test (F1 0,638, recall 0,664). Fungsi tangga dapat menurunkan prediksi tajam ke bawah P15, sedangkan model linear dan aditif cenderung menarik prediksi ke tengah.
3. Residual Moran's I LightGBM (0,610) adalah yang terendah, karena model memakai ketiga spatial lag sekaligus. Penurunannya tetap kecil.

### SHAP

Ranking rata-rata $|\phi_j|$ di test (mm): `clim_train` 57,2; `cos_m` 17,8; `S_idw_lag1` 17,0; `y_lag1` 12,0; `y_lag12` 12,0; `nino34_lag1` 10,9; `S_knn4_lag1` 9,4; `dmi_lag3` 9,3.

- Musim dan lokasi (`clim_train`, `cos_m`) mendominasi, sama seperti ST-MARS.
- Spatial lag dipakai LightGBM (`S_idw_lag1` peringkat 3), padahal ST-MARS tidak memilihnya. Pohon dapat memilih spatial lag atau `y_lag1` secara bergantian di cabang berbeda, sedangkan MARS memilih satu yang terbaik secara global.

Grafik `nb04_shap_dependence.png`:

- `nino34_lag1`: kontribusi −5 sampai +10 mm saat Niño 3.4 di bawah −0,3, memuncak +10 sampai +20 mm tepat di atas −0,3, turun bertahap sampai sekitar 1, lalu jatuh ke −30 sampai −50 mm saat Niño 3.4 di atas 1,2. Titik balik dari naik ke turun berada di sekitar knot ST-MARS (−0,31). Dua model yang sangat berbeda menemukan ambang yang sama, meskipun LightGBM menambahkan tangga besar kedua di sekitar 1,2 yang tidak ada di ST-MARS.
- `dmi_lag1`: kontribusi datar di tengah rentang, dengan lonjakan +20 sampai +60 mm pada DMI −0,45 dan −30 sampai −40 mm pada DMI 0,95. Kedua lonjakan berada di ujung rentang dan masing-masing hanya didukung satu atau dua bulan peristiwa IOD. Ini gejala yang sama dengan knot ekor MARS sebelum `endspan` dinaikkan (NB 02 §2.5), jadi efek DMI ini sebaiknya tidak ditafsirkan sebagai hubungan fisis yang kuat.
- `S_queen_lag1`: hampir datar dengan kontribusi kecil (−6 sampai +8 mm). Bentuknya naik bertahap dengan tangga di sekitar 400 mm.

## Rujukan

- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems, 30*, 3146–3154.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems, 30*, 4765–4774.
- Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence, 2*(1), 56–67. https://doi.org/10.1038/s42256-019-0138-9
