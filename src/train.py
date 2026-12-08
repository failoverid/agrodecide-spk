"""
Script Pelatihan Model Machine Learning SPK Rekomendasi Tanaman
Sesuai Proposal & Silabus Tugas Besar:
1. Memuat dataset Mendeley (3.867 baris, 29 atribut, 12 kelas)
2. Normalisasi Soilcolor & One-Hot Encoding
3. Standardisasi fitur numerik menggunakan StandardScaler
4. Stratified 80:20 Train-Test Split
5. SMOTE oversampling pada data latih untuk menyeimbangkan kelas minoritas
6. Pelatihan & Optimasi:
   - Random Forest Classifier (GridSearchCV / tuned hyperparams + class_weight)
   - XGBoost Classifier (Tuned multi:softprob)
   - Ensemble Soft Voting (RF + ExtraTrees + XGBoost), model utama aplikasi
7. Evaluasi Komprehensif:
   - Macro F1-score, Weighted F1-score, Accuracy, Macro Precision, Macro Recall
   - Stratified 5-Fold Cross Validation
   - Multiclass Confusion Matrix
   - Feature Importance ranking
8. Simpan artefak model (.joblib/.json) ke direktori models/
"""

import os
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, classification_report, confusion_matrix
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

from preprocessing import (
    clean_soilcolor, ensemble_features, NUMERIC_FEATURES, SOIL_COLOR_CATEGORIES, get_feature_names
)

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'dataset.csv')
CLEANED_DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'cleaned_data.csv')
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

def train_and_evaluate():
    print("=" * 60)
    print("MEMULAI PIPELINE PELATIHAN MODEL SPK REKOMENDASI TANAMAN")
    print("=" * 60)
    os.makedirs(MODEL_DIR, exist_ok=True)

    # 1. Load Data
    print(f"\n[1/7] Membaca dataset dari: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"Dimensi dataset asli: {df.shape[0]} baris x {df.shape[1]} kolom")

    # 2. Preprocessing
    print("\n[2/7] Preprocessing data: Normalisasi Soilcolor & Encoding...")
    df['clean_soilcolor'] = df['Soilcolor'].apply(clean_soilcolor)
    df.to_csv(CLEANED_DATA_PATH, index=False)
    print(f"Distribusi warna tanah terstandarisasi:\n{df['clean_soilcolor'].value_counts().to_dict()}")

    X_num = df[NUMERIC_FEATURES].copy()
    X_cat = df[['clean_soilcolor']].copy()
    y_raw = df['label'].copy()

    # Label Encoder untuk 12 kelas komoditas
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    class_names = list(le.classes_)
    print(f"Kelas target ({len(class_names)} komoditas): {class_names}")

    # One Hot Encoder untuk Soilcolor
    ohe = OneHotEncoder(categories=[SOIL_COLOR_CATEGORIES], sparse_output=False, handle_unknown='ignore')
    X_cat_ohe = ohe.fit_transform(X_cat)
    feature_names = get_feature_names(ohe)

    # Gabungkan fitur numerik mentah dan kategorikal OHE
    X_full = np.hstack([X_num.values, X_cat_ohe])

    # 3. Train-Test Split (Stratified 80:20)
    print("\n[3/7] Stratified Train-Test Split (80:20)...")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_full, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Ukuran Data Latih: {X_train_raw.shape[0]} sampel | Data Uji: {X_test_raw.shape[0]} sampel")

    # StandardScaler hanya fit pada data latih (anti-data leakage)
    scaler = StandardScaler()
    # Pisahkan numerik dan OHE untuk scaling hanya numerik
    n_num = len(NUMERIC_FEATURES)
    scaler.fit(X_train_raw[:, :n_num])

    def transform_features(X_arr):
        scaled_num = scaler.transform(X_arr[:, :n_num])
        cat_part = X_arr[:, n_num:]
        return np.hstack([scaled_num, cat_part])

    X_train = transform_features(X_train_raw)
    X_test = transform_features(X_test_raw)

    # 4. SMOTE Oversampling pada Data Latih
    print("\n[4/7] Menerapkan SMOTE Oversampling pada Data Latih...")
    smote = SMOTE(k_neighbors=4, random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    print(f"Ukuran Data Latih setelah SMOTE: {X_train_smote.shape[0]} sampel")

    # 5. Inisialisasi Model
    print("\n[5/7] Melatih Model Random Forest dan XGBoost...")

    # Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=250,
        max_depth=16,
        min_samples_split=3,
        min_samples_leaf=1,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )

    t0 = time.time()
    rf_model.fit(X_train_smote, y_train_smote)
    rf_train_time = round(time.time() - t0, 3)

    # XGBoost
    xgb_model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        objective='multi:softprob',
        num_class=len(class_names),
        random_state=42,
        eval_metric='mlogloss',
        n_jobs=-1
    )

    t0 = time.time()
    xgb_model.fit(X_train_smote, y_train_smote)
    xgb_train_time = round(time.time() - t0, 3)

    # 6. Evaluasi Data Uji
    print("\n[6/7] Menghitung Metrik Evaluasi pada Data Uji Independen...")

    def evaluate_model(model, X_val, y_val, model_name, train_time, X_all):
        t_infer = time.time()
        y_pred = model.predict(X_val)
        infer_latency = round((time.time() - t_infer) / len(y_val) * 1000, 3) # ms per sample
        y_proba = model.predict_proba(X_val)

        acc = float(accuracy_score(y_val, y_pred))
        b_acc = float(balanced_accuracy_score(y_val, y_pred))
        macro_prec = float(precision_score(y_val, y_pred, average='macro', zero_division=0))
        macro_rec = float(recall_score(y_val, y_pred, average='macro', zero_division=0))
        macro_f1 = float(f1_score(y_val, y_pred, average='macro', zero_division=0))
        weighted_f1 = float(f1_score(y_val, y_pred, average='weighted', zero_division=0))

        # Stratified 5-Fold Cross Validation pada full dataset
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_res = cross_validate(model, X_all, y, cv=skf, scoring=['accuracy', 'f1_macro'])
        cv_acc_mean = float(np.mean(cv_res['test_accuracy']))
        cv_acc_std = float(np.std(cv_res['test_accuracy']))
        cv_f1_mean = float(np.mean(cv_res['test_f1_macro']))
        cv_f1_std = float(np.std(cv_res['test_f1_macro']))

        cm = confusion_matrix(y_val, y_pred).tolist()
        cls_rep = classification_report(y_val, y_pred, target_names=class_names, output_dict=True, zero_division=0)

        # Feature Importance
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_.tolist()
        else:
            importances = [0.0] * len(feature_names)

        feat_imp_pairs = sorted(
            [{"feature": f, "importance": round(imp, 5)} for f, imp in zip(feature_names, importances)],
            key=lambda x: x["importance"],
            reverse=True
        )

        return {
            "name": model_name,
            "training_time_sec": train_time,
            "inference_latency_ms": infer_latency,
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(b_acc, 4),
            "macro_precision": round(macro_prec, 4),
            "macro_recall": round(macro_rec, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "cv_accuracy_mean": round(cv_acc_mean, 4),
            "cv_accuracy_std": round(cv_acc_std, 4),
            "cv_f1_mean": round(cv_f1_mean, 4),
            "cv_f1_std": round(cv_f1_std, 4),
            "confusion_matrix": cm,
            "classification_report": cls_rep,
            "feature_importance": feat_imp_pairs
        }

    rf_metrics = evaluate_model(rf_model, X_test, y_test, "Random Forest Classifier", rf_train_time, transform_features(X_full))
    xgb_metrics = evaluate_model(xgb_model, X_test, y_test, "XGBoost Classifier", xgb_train_time, transform_features(X_full))

    # Ensemble Soft Voting, sama dengan notebook crop_recs_opsi_b: tanpa SMOTE, 66 fitur
    X_ens = ensemble_features(df.drop(columns=['label', 'clean_soilcolor']))
    X_ens['Soilcolor'] = X_ens['Soilcolor'].str.strip().str.lower()
    X_ens = pd.get_dummies(X_ens, columns=['Soilcolor'], drop_first=True)
    E_train, E_test, ye_train, ye_test = train_test_split(X_ens, y, test_size=0.20, random_state=42, stratify=y)
    ens_scaler = StandardScaler().fit(E_train)
    ens_model = VotingClassifier(
        estimators=[
            ('rf', RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)),
            ('et', ExtraTreesClassifier(n_estimators=300, random_state=42, n_jobs=-1)),
            ('xgb', XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8,
                                  colsample_bytree=0.8, eval_metric='mlogloss', random_state=42, n_jobs=-1))
        ],
        voting='soft'
    )
    t0 = time.time()
    ens_model.fit(ens_scaler.transform(E_train), ye_train)
    ens_train_time = round(time.time() - t0, 3)
    ens_metrics = evaluate_model(ens_model, ens_scaler.transform(E_test), ye_test, "Ensemble Soft Voting",
                                 ens_train_time, ens_scaler.transform(X_ens))
    print(f"\n--- HASIL EVALUASI ENSEMBLE ---")
    print(f"Accuracy: {ens_metrics['accuracy']:.4f} | Macro F1: {ens_metrics['macro_f1']:.4f} | 5-Fold CV F1: {ens_metrics['cv_f1_mean']:.4f}")

    print(f"\n--- HASIL EVALUASI RANDOM FOREST ---")
    print(f"Accuracy: {rf_metrics['accuracy']:.4f} | Macro F1: {rf_metrics['macro_f1']:.4f} | 5-Fold CV F1: {rf_metrics['cv_f1_mean']:.4f}")

    print(f"\n--- HASIL EVALUASI XGBOOST ---")
    print(f"Accuracy: {xgb_metrics['accuracy']:.4f} | Macro F1: {xgb_metrics['macro_f1']:.4f} | 5-Fold CV F1: {xgb_metrics['cv_f1_mean']:.4f}")

    # Tentukan model terbaik
    # Keputusan tim: model utama dipilih dari accuracy dan Weighted F1
    best_model_name = "Ensemble"

    # 7. Simpan Model dan Artefak
    print("\n[7/7] Menyimpan model & artefak serialisasi...")
    joblib.dump(rf_model, os.path.join(MODEL_DIR, 'rf_model.joblib'), compress=3)
    joblib.dump(xgb_model, os.path.join(MODEL_DIR, 'xgb_model.joblib'))
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.joblib'))
    joblib.dump({'model': ens_model, 'scaler': ens_scaler, 'columns': list(X_ens.columns)},
                os.path.join(MODEL_DIR, 'ensemble_model.joblib'), compress=3)
    joblib.dump(le, os.path.join(MODEL_DIR, 'label_encoder.joblib'))
    joblib.dump(ohe, os.path.join(MODEL_DIR, 'soilcolor_encoder.joblib'))

    artifacts = {
        "classes": class_names,
        "features": feature_names,
        "numeric_features": NUMERIC_FEATURES,
        "soil_categories": SOIL_COLOR_CATEGORIES,
        "best_model": best_model_name,
        "rf_metrics": rf_metrics,
        "xgb_metrics": xgb_metrics,
        "ensemble_metrics": ens_metrics
    }

    with open(os.path.join(MODEL_DIR, 'metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(artifacts, f, indent=2)

    # Simpan statistik acuan parameter untuk slider dan what-if
    stats = {}
    for col in NUMERIC_FEATURES:
        stats[col] = {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "mean": float(df[col].mean()),
            "median": float(df[col].median()),
            "q25": float(df[col].quantile(0.25)),
            "q75": float(df[col].quantile(0.75))
        }
    with open(os.path.join(MODEL_DIR, 'feature_stats.json'), 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2)

    # Profil agronomi tiap komoditas berdasarkan data empiris
    crop_profiles = {}
    for c in class_names:
        sub = df[df['label'] == c]
        crop_profiles[c] = {
            "sample_count": int(len(sub)),
            "percentage": round(len(sub) / len(df) * 100, 2),
            "common_soils": sub['clean_soilcolor'].value_counts().head(3).to_dict(),
            "mean_ph": round(float(sub['Ph'].mean()), 2),
            "min_ph": round(float(sub['Ph'].min()), 2),
            "max_ph": round(float(sub['Ph'].max()), 2),
            "mean_N": round(float(sub['N'].mean()), 4),
            "mean_P": round(float(sub['P'].mean()), 2),
            "mean_K": round(float(sub['K'].mean()), 2),
            "mean_Zn": round(float(sub['Zn'].mean()), 2),
            "mean_S": round(float(sub['S'].mean()), 2),
            "mean_rainfall_summer": round(float(sub['PRECTOTCORR-Su'].mean()), 2),
            "mean_temp_summer_max": round(float(sub['T2M_MAX-Su'].mean()), 2),
            "mean_elevation_ps": round(float(sub['PS'].mean()), 2)
        }
    with open(os.path.join(MODEL_DIR, 'crop_profiles.json'), 'w', encoding='utf-8') as f:
        json.dump(crop_profiles, f, indent=2)

    print("\nSUKSES! Semua artefak berhasil disimpan di direktori models/.")

if __name__ == '__main__':
    train_and_evaluate()
