"""
Module Preprocessing Data SPK Rekomendasi Tanaman
Sesuai Dokumen Proposal SPK FATISDA UNS:
- Penanganan inkonsistensi string Soilcolor (case-folding & grouping)
- One-Hot Encoding fitur kategorikal
- Penskalaan fitur numerik (StandardScaler)
- Encoding label target multi-class
"""

import re
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder

SOIL_COLOR_CATEGORIES = ['black', 'brown', 'gray', 'other', 'red', 'reddish brown']

NUMERIC_FEATURES = [
    'Ph', 'K', 'P', 'N', 'Zn', 'S',
    'QV2M-W', 'QV2M-Sp', 'QV2M-Su', 'QV2M-Au',
    'T2M_MAX-W', 'T2M_MAX-Sp', 'T2M_MAX-Su', 'T2M_MAX-Au',
    'T2M_MIN-W', 'T2M_MIN-Sp', 'T2M_MIN-Su', 'T2M_MIN-Au',
    'PRECTOTCORR-W', 'PRECTOTCORR-Sp', 'PRECTOTCORR-Su', 'PRECTOTCORR-Au',
    'WD10M', 'GWETTOP', 'CLOUD_AMT', 'WS2M_RANGE', 'PS'
]

FEATURE_DESCRIPTIONS = {
    'Ph': 'Tingkat Keasaman Tanah (pH)',
    'K': 'Kalium / Potassium Tanah (mg/kg)',
    'P': 'Fosfor / Phosphorus Tanah (mg/kg)',
    'N': 'Nitrogen Tanah (%)',
    'Zn': 'Seng / Zinc Tanah (mg/kg)',
    'S': 'Sulfur / Belerang Tanah (mg/kg)',
    'QV2M-W': 'Kelembapan Udara 2m Musim Dingin/Winter (g/kg)',
    'QV2M-Sp': 'Kelembapan Udara 2m Musim Semi/Spring (g/kg)',
    'QV2M-Su': 'Kelembapan Udara 2m Musim Panas/Summer (g/kg)',
    'QV2M-Au': 'Kelembapan Udara 2m Musim Gugur/Autumn (g/kg)',
    'T2M_MAX-W': 'Suhu Udara Maksimal Harian Winter (°C)',
    'T2M_MAX-Sp': 'Suhu Udara Maksimal Harian Spring (°C)',
    'T2M_MAX-Su': 'Suhu Udara Maksimal Harian Summer (°C)',
    'T2M_MAX-Au': 'Suhu Udara Maksimal Harian Autumn (°C)',
    'T2M_MIN-W': 'Suhu Udara Minimal Harian Winter (°C)',
    'T2M_MIN-Sp': 'Suhu Udara Minimal Harian Spring (°C)',
    'T2M_MIN-Su': 'Suhu Udara Minimal Harian Summer (°C)',
    'T2M_MIN-Au': 'Suhu Udara Minimal Harian Autumn (°C)',
    'PRECTOTCORR-W': 'Curah Hujan Total Terkoreksi Winter (mm)',
    'PRECTOTCORR-Sp': 'Curah Hujan Total Terkoreksi Spring (mm)',
    'PRECTOTCORR-Su': 'Curah Hujan Total Terkoreksi Summer (mm)',
    'PRECTOTCORR-Au': 'Curah Hujan Total Terkoreksi Autumn (mm)',
    'WD10M': 'Arah Angin Rata-rata 10m (derajat)',
    'GWETTOP': 'Indeks Kebasahan Lapisan Atas Tanah (0 - 1)',
    'CLOUD_AMT': 'Persentase Tutupan Awan Rata-rata (%)',
    'WS2M_RANGE': 'Fluktuasi Rentang Kecepatan Angin 2m (m/s)',
    'PS': 'Tekanan Udara Permukaan / Elevasi (kPa)',
    'Soilcolor': 'Warna Fisik Karakteristik Tanah'
}

def clean_soilcolor(val: str) -> str:
    """Membersihkan variasi teks warna tanah menjadi 6 kategori baku."""
    v = str(val).lower().strip()
    if 'black' in v:
        return 'black'
    if 'gray' in v or 'grey' in v:
        return 'gray'
    if any(k in v for k in ['reddish brown', 'redish brown', 'reddis brown', 'redishbrown', 'reddish broown', 'red brown', 'reddish;moist', 'reddish brown;moist']):
        return 'reddish brown'
    if 'red' in v:
        return 'red'
    if 'brown' in v:
        return 'brown'
    return 'other'

def ensemble_features(df: pd.DataFrame) -> pd.DataFrame:
    """Fitur model ensemble (notebook crop_recs_opsi_b): 27 numerik + 7 turunan. Soilcolor di-encode terpisah."""
    d = df.copy()
    d['NPK_Total'] = d['N'] + d['P'] + d['K']
    d['K_to_P_Ratio'] = d['K'] / (d['P'] + 1e-5)
    d['N_to_S_Ratio'] = d['N'] / (d['S'] + 1e-5)
    for name, prefix in [('Annual_Precip_Mean', 'PRECTOTCORR'), ('Annual_MaxTemp_Mean', 'T2M_MAX'), ('Annual_MinTemp_Mean', 'T2M_MIN')]:
        d[name] = d[[f'{prefix}-{s}' for s in ('W', 'Sp', 'Su', 'Au')]].mean(axis=1)
    d['Temp_Diff_Summer_Winter'] = d['T2M_MAX-Su'] - d['T2M_MIN-W']
    return d

def get_feature_names(ohe: OneHotEncoder) -> list:
    """Mengembalikan daftar lengkap nama fitur setelah One-Hot Encoding."""
    soil_cols = [f"Soilcolor_{cat}" for cat in ohe.categories_[0]]
    return NUMERIC_FEATURES + soil_cols
