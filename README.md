# Segmentasi & Klasifikasi Segmen Nasabah Transaksi Perbankan

Proyek portofolio *end-to-end machine learning* (pengembangan lanjutan dari submission Dicoding Belajar Machine Learning untuk Pemula / BMLP) yang menggabungkan **K-Means Clustering** dan **klasifikasi supervised (Decision Tree & Random Forest)** beserta **studi ablasi** pada data transaksi perbankan.

> **Catatan Konteks:** Label target dihasilkan dari segmentasi berbasis `CustomerAge` dan `AccountBalance` (*life-stage & wealth tier*), **bukan** label penipuan (*fraud*) atau skor risiko kredit terverifikasi.

## Ringkasan Peningkatan dari Versi Awal

- **Perbaikan kebocoran skala fitur (`Location`)**: pendekatan awal memasukkan `Location` hasil `LabelEncoder` (`0–42`, `std = 12,30`) tanpa *scaling* ke K-Means sehingga PC1 menyerap **98,49%** varians dan cluster terbelah berdasarkan urutan abjad kota (korelasi `-0,8644`, Silhouette semu `0,6017`).
- **Validasi multi-metrik & eksternal**: pemilihan jumlah cluster memakai *Inertia (Elbow)*, *Silhouette Score*, *Davies-Bouldin Index*, dan *Calinski-Harabasz*, serta divalidasi secara eksternal terhadap profesi (`CustomerOccupation`) dengan uji statistik ANOVA/Kruskal-Wallis dan Chi-Square.
- **Pembingkaian klasifikasi yang jujur**: memisahkan eksperimen **Model Surrogate (Fitur Lengkap)** dan **Studi Ablasi (Tanpa `CustomerAge` & `AccountBalance`)** dengan `ColumnTransformer` + `Pipeline` untuk mencegah *data leakage*.
- **Format artefak standar**: menyimpan seluruh pipeline `scikit-learn` ke format `.joblib` (bukan `.h5`), lengkap dengan pemetaan label, daftar fitur, metrik, dan versi `scikit-learn`.
- **Reproduksibilitas offline**: dataset bersih `data/transactions_clean.csv` disertakan sehingga notebook dapat dijalankan tanpa akses internet (`LOAD_FROM_URL = False`).

## Struktur Repositori

```text
data_analisis/
├── notebooks/
│   ├── 01_customer_segmentation_clustering.ipynb
│   └── 02_segment_classification.ipynb
├── data/
│   ├── transactions_clean.csv
│   └── transactions_clustered.csv
├── models/
│   ├── clustering_pipeline.joblib
│   ├── clustering_pca_comparison.joblib
│   ├── segment_classifier_rf.joblib
│   └── segment_classifier_ablation_rf.joblib
├── images/
│   ├── eda_distributions.png
│   ├── eda_occupation_profile.png
│   ├── clustering_k_selection.png
│   ├── clustering_segments_2d.png
│   ├── classification_confusion_matrices.png
│   ├── classification_feature_importance.png
│   └── classification_ablation_cm.png
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset

- **Baseline bersih**: `data/transactions_clean.csv` (**2.135 baris × 9 kolom**, 0 missing values, 0 duplikat).
- **Fitur numerik**: `TransactionAmount`, `CustomerAge`, `TransactionDuration`, `LoginAttempts`, `AccountBalance`.
- **Fitur kategorikal**: `TransactionType` (2 kelas), `Channel` (3 kelas), `CustomerOccupation` (4 profesi), `Location` (43 kota — tidak dipakai sebagai input model).
- **Hasil clustering**: `data/transactions_clustered.csv` (**2.135 baris × 11 kolom**, termasuk `Cluster` dan `SegmentName`).

## Ringkasan Hasil Eksperimen

### 1. Segmentasi Nasabah (K-Means Clustering)

Pipeline utama (`StandardScaler` + `KMeans`) menggunakan fitur `CustomerAge` dan `AccountBalance` dengan `k = 4` (`random_state = 42`, `n_init = 10`):

| Eksperimen | Fitur | Silhouette (ruang model) | Davies-Bouldin | Catatan |
|---|---:|---:|---:|---|
| Naive (lama, `k = 2`) | 6 | 0,6017 | — | Semu; didominasi kode abjad `Location` tanpa scaling |
| PCA Pembanding (5 numerik → 2D, `k = 4`) | 5 | 0,3672 | 2,0724 | Varians tersimpan 47,6%; Silhouette ruang 5D = 0,1447 |
| **Model Final (`Age + Balance`, `k = 4`)** | **2** | **0,4918** | **0,7642** | **Calinski-Harabasz = 2.699,7; tervalidasi profesi** |

Profil empat segmen yang terbentuk (diurutkan berdasarkan rata-rata saldo menaik):

| Cluster | Nama Segmen | Jumlah (%) | Rata-rata Usia | Rata-rata Saldo | Transaksi Credit | Profesi Dominan (Eksternal) |
|---:|---|---:|---:|---:|---:|---|
| 0 | Young Low-Balance | 642 (30,07%) | 25,40 thn | $1.192,86 | 20,87% | Student (81,2%) |
| 1 | Older Moderate-Balance | 756 (35,41%) | 62,31 thn | $4.356,97 | 23,28% | Retired (65,9%) |
| 2 | Mid-Career Growing | 418 (19,58%) | 35,53 thn | $7.393,93 | 20,10% | Engineer (56,2%) |
| 3 | Senior High-Balance | 319 (14,94%) | 53,31 thn | $11.675,39 | 28,21% | Doctor (86,5%) |

Hasil uji statistik menunjukkan perbedaan sangat signifikan pada `CustomerAge`, `AccountBalance`, dan `CustomerOccupation` ($p < 10^{-100}$), serta signifikan ringan pada `TransactionType` ($p = 0{,}0365$). Sebaliknya, `TransactionAmount` ($p = 0{,}8833$), `TransactionDuration` ($p = 0{,}7465$), `LoginAttempts` ($p = 0{,}4235$), dan `Channel` ($p = 0{,}8603$) tidak berbeda signifikan antar segmen.

### 2. Klasifikasi Segmen & Studi Ablasi

Pembagian data menggunakan skema **80% latih (1.708 baris) / 20% uji (427 baris)** secara *stratified* (`random_state = 42`), dengan `GridSearchCV` 5-fold *StratifiedKFold* (metrik `f1_macro`):

| Model | Fitur | Best Params | CV F1-Macro | Test Accuracy | Test F1-Macro |
|---|---:|---|---:|---:|---:|
| Decision Tree (Full Surrogate) | 8 | default | — | **0,9836** | **0,9807** |
| Tuned Random Forest (Full Surrogate) | 8 | `max_depth=10`, `min_samples_split=2`, `n_estimators=100` | 0,9644 | 0,9813 | 0,9774 |
| Tuned Random Forest (Ablasi: tanpa Age & Balance) | 6 | `max_depth=5`, `min_samples_split=5`, `n_estimators=200` | 0,6988 | 0,7049 | 0,6848 |

- Pada eksperimen *Full Surrogate*, Decision Tree hanya berbeda **1 baris prediksi benar** dari Tuned Random Forest (420 vs 419 dari 427 data uji). `AccountBalance` (`0,329`) dan `CustomerAge` (`0,286`) menyumbang **61,53%** *feature importance* pada Random Forest penuh.
- Pada eksperimen *Ablasi* (tanpa usia dan saldo), performa tetap jauh di atas tebakan acak (25%): `Young Low-Balance` (F1 `0,8618`) dan `Older Moderate-Balance` (F1 `0,7724`) cukup terpisah lewat profesi, sementara `Mid-Career Growing` (F1 `0,4972`) dan `Senior High-Balance` (F1 `0,6077`) lebih sering tumpang tindih karena kesamaan profesi (*Engineer* dan *Doctor*).

## Visualisasi

### Distribusi Data & Profil Profesi
![Distribusi Fitur](images/eda_distributions.png)
![Profil Profesi](images/eda_occupation_profile.png)

### Evaluasi & Hasil Clustering
![Pemilihan k](images/clustering_k_selection.png)
![Segmen K-Means](images/clustering_segments_2d.png)

### Evaluasi Klasifikasi & Studi Ablasi
![Confusion Matrix Surrogate](images/classification_confusion_matrices.png)
![Feature Importance Surrogate](images/classification_feature_importance.png)
![Evaluasi Studi Ablasi](images/classification_ablation_cm.png)

## Artefak Model (`.joblib`)

| File | Isi | Ukuran |
|---|---|---:|
| `models/clustering_pipeline.joblib` | Bundle `StandardScaler` + `KMeans (k=4)`, `label_map`, nama segmen, dan metrik | ~10 KB |
| `models/clustering_pca_comparison.joblib` | Bundle pembanding `StandardScaler` + `PCA(2)` + `KMeans (k=4)` | ~11 KB |
| `models/segment_classifier_rf.joblib` | Pipeline `ColumnTransformer` + Tuned Random Forest (fitur lengkap) | ~2,1 MB |
| `models/segment_classifier_ablation_rf.joblib` | Pipeline `ColumnTransformer` + Tuned Random Forest (studi ablasi) | ~972 KB |

Artefak disimpan dan diuji menggunakan `scikit-learn 1.4.0`, `pandas 2.0.0`, `numpy 1.26.3`, dan `joblib 1.3.2`.

## Cara Menjalankan

```bash
# 1. Buat & aktifkan virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Instal dependensi
python -m pip install -r requirements.txt

# 3. Jalankan Jupyter Notebook
jupyter notebook
```

Jalankan notebook secara berurutan dari folder `notebooks/`:

1. `01_customer_segmentation_clustering.ipynb` (memuat `data/transactions_clean.csv`, menyimpan `data/transactions_clustered.csv`, gambar EDA/clustering, dan artefak clustering).
2. `02_segment_classification.ipynb` (memuat `data/transactions_clustered.csv`, melatih model surrogate & ablasi, menyimpan gambar evaluasi dan artefak klasifikasi).
