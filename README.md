# AgroDecide DSS: Sistem Pendukung Keputusan Rekomendasi Tanaman Berbasis Machine Learning

Aplikasi Sistem Pendukung Keputusan (Decision Support System / DSS) untuk rekomendasi komoditas tanaman berdasarkan 28 parameter agro-klimatik dan karakteristik tanah terukur. Dikembangkan berdasarkan dokumen proposal dan rubrik evaluasi Tugas Besar Proyek SPK (TBP-SPK FATISDA Universitas Sebelas Maret 2026).

---

## Arsitektur Sistem Tiga Subsistem (Turban)

1. **Database Management Subsystem (DBMS)**
   - Dataset historis 3.867 observasi dengan 29 atribut dari Ethiopian Agricultural Transformation Agency (ATA) dan data satelit NASA POWER.
   - Pipeline pemrosesan data: normalisasi ejaan warna tanah (case-folding dan grouping ke 6 kategori baku), One-Hot Encoding, StandardScaler untuk fitur numerik, dan SMOTE oversampling untuk penyeimbangan kelas minoritas pada data latih.

2. **Model Base Management System (MBMS)**
   - Algoritma ensemble decision-tree: Ensemble Soft Voting (Random Forest, ExtraTrees, XGBoost) sebagai model utama, dengan XGBoost dan Random Forest sebagai pembanding.
   - Penilaian probabilitas kecocokan multiclass (12 komoditas) menggunakan fungsi softmax / majority voting.
   - Validasi: Stratified 80:20 Train-Test Split, Stratified 5-Fold Cross Validation, Macro F1-Score, Balanced Accuracy, dan Confusion Matrix.
   - Analisis Feature Importance objektif (impurity reduction dan split gain).

3. **Dialog Generation and Management System (DGMS)**
   - Antarmuka berbasis web menggunakan Python dan Streamlit.
   - Form input terstruktur per tab: Karakteristik dan Hara Tanah, Cuaca Musiman 4 Musim (Winter, Spring, Summer, Autumn), serta Parameter Atmosfer/Elevasi/Hidrologi.
   - Visualisasi interaktif Plotly (diagram batang probabilitas, heatmap confusion matrix, komparasi feature importance, grafik delta pergeseran what-if).
   - Halaman Evaluasi Model: perbandingan metrik Ensemble, XGBoost, dan Random Forest, rincian per komoditas, confusion matrix, dan feature importance.
   - Fitur analitik: What-If Analysis, Analisis Sensitivitas (deteksi switching points ranking stability), Batch Prediction (unggah CSV untuk multi-lahan), dan Katalog Agronomi 12 Komoditas.

---

## 12 Komoditas Tanaman Target
- Teff (Eragrostis tef)
- Jagung / Maize (Zea mays)
- Gandum / Wheat (Triticum aestivum)
- Jelai / Barley (Hordeum vulgare)
- Kacang / Bean (Phaseolus vulgaris)
- Kacang Kapri / Pea (Pisum sativum)
- Sorgum (Sorghum bicolor)
- Dagussa / Finger Millet (Eleusine coracana)
- Biji Niger / Noug (Guizotia abyssinica)
- Kentang / Potato (Solanum tuberosum)
- Cabai Merah / Red Pepper (Capsicum annuum)
- Bera Lahan / Fallow Land (Istirahat Pemulihan Lahan)

---

## Struktur Direktori Proyek

```
d:\Work\2026\Q4\SPK\
├── app.py                     # Entry point aplikasi antarmuka web Streamlit
├── config.py                  # Konfigurasi, profil agronomi 12 tanaman, dan preset skenario
├── run_app.bat                # Script peluncur untuk Windows
├── requirements.txt           # Daftar dependensi Python
├── README.md                  # Dokumentasi teknis sistem
├── src/
│   ├── preprocessing.py       # Pembersihan, normalisasi Soilcolor, OHE, dan scaling
│   ├── train.py               # Pelatihan model (RF, XGBoost, Ensemble, 5-Fold CV)
│   ├── predictor.py           # Engine inferensi, perankingan probabilitas, dan what-if
│   ├── sensitivity.py         # Engine analisis sensitivitas dan stabilitas peringkat
│   └── ui_components.py       # CSS dan visualisasi Plotly
├── models/                    # Artefak model terlatih dan file metrik
│   ├── rf_model.joblib        # Model Random Forest serialisasi
│   ├── ensemble_model.joblib  # Model utama (soft voting)
│   ├── xgb_model.joblib       # Model XGBoost serialisasi
│   ├── scaler.joblib          # StandardScaler fitted
│   ├── label_encoder.joblib   # LabelEncoder 12 kelas komoditas
│   ├── soilcolor_encoder.joblib # OneHotEncoder untuk warna tanah
│   ├── metrics.json           # Hasil evaluasi akurasi, Macro F1, CV, dan Confusion Matrix
│   ├── feature_stats.json     # Acuan statistik deskriptif tiap variabel
│   └── crop_profiles.json     # Profil kebutuhan hara empiris 12 komoditas
└── data/
    ├── dataset.csv            # Dataset asli Mendeley (3.867 baris)
    └── cleaned_data.csv       # Dataset setelah normalisasi Soilcolor
```

---

## Cara Menjalankan Aplikasi

### Metode 1: Peluncur Windows
Jalankan file `run_app.bat` di folder proyek. Skrip akan memverifikasi model dan membuka aplikasi di browser (`http://localhost:8501`).

### Metode 2: Terminal / Command Prompt
```bash
# 1. Pastikan dependensi terpasang
pip install -r requirements.txt

# 2. (Opsional) Latih ulang model jika dataset diperbarui
python src/train.py

# 3. Jalankan aplikasi web Streamlit
streamlit run app.py
```

---

## Tim Pengembang Proyek
Program Studi Sains Data - FATISDA Universitas Sebelas Maret (2026)
- Alfansyah Putra Raja D. (L0223003)
- Asyifa Nur Fadhilah (L0223004)
- Salsabila Sekar Nadia (L0223041)
