"""
Inference & Prediction Engine for SPK Rekomendasi Tanaman
Menghandle:
- Load model & artefak serialisasi dengan lazy loading
- Transformasi data masukan pengguna
- Perhitungan probabilitas & peringkat kesesuaian 12 komoditas
- What-If Analysis delta computation
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from preprocessing import (
    clean_soilcolor, ensemble_features, NUMERIC_FEATURES
)

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

class CropPredictor:
    def __init__(self):
        self._rf_model = None
        self._xgb_model = None
        self._ensemble = None
        self.scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.joblib'))
        self.le = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.joblib'))
        self.ohe = joblib.load(os.path.join(MODEL_DIR, 'soilcolor_encoder.joblib'))

        with open(os.path.join(MODEL_DIR, 'metrics.json'), 'r', encoding='utf-8') as f:
            self.metrics = json.load(f)
        with open(os.path.join(MODEL_DIR, 'feature_stats.json'), 'r', encoding='utf-8') as f:
            self.stats = json.load(f)
        with open(os.path.join(MODEL_DIR, 'crop_profiles.json'), 'r', encoding='utf-8') as f:
            self.crop_profiles = json.load(f)

        self.classes = list(self.le.classes_)

    @property
    def xgb_model(self):
        if self._xgb_model is None:
            self._xgb_model = joblib.load(os.path.join(MODEL_DIR, 'xgb_model.joblib'))
        return self._xgb_model

    @property
    def rf_model(self):
        if self._rf_model is None:
            self._rf_model = joblib.load(os.path.join(MODEL_DIR, 'rf_model.joblib'))
        return self._rf_model

    @property
    def ensemble(self):
        if self._ensemble is None:
            art = joblib.load(os.path.join(MODEL_DIR, 'ensemble_model.joblib'))
            for est in art['model'].estimators_:
                est.n_jobs = 1  # untuk beberapa baris, thread pool lebih lambat daripada satu core
            self._ensemble = art
        return self._ensemble

    def _proba(self, rows: list, model_name: str) -> np.ndarray:
        name = model_name.lower()
        if 'ensemble' not in name:
            model = self.xgb_model if 'xgb' in name else self.rf_model
            return model.predict_proba(np.vstack([self.prepare_vector(r) for r in rows]))

        art = self.ensemble
        df = pd.DataFrame([{k: float(r.get(k, self.stats[k]['median'])) for k in NUMERIC_FEATURES} for r in rows])
        X = ensemble_features(df).reindex(columns=art['columns'], fill_value=0)
        for i, r in enumerate(rows):
            soil = str(r.get('Soilcolor', 'brown')).strip().lower()
            col = f'Soilcolor_{soil}'
            if col not in X.columns and soil != 'black':  # 'black' = kategori acuan (semua dummy 0)
                col = f'Soilcolor_{clean_soilcolor(soil)}'
            if col in X.columns:
                X.loc[i, col] = 1
        return art['model'].predict_proba(art['scaler'].transform(X))

    def prepare_vector(self, input_dict: dict) -> np.ndarray:
        """Menyiapkan 1 baris vektor fitur berurutan (numerik ter-scale + OHE)."""
        num_vals = [float(input_dict.get(k, self.stats[k]['median'])) for k in NUMERIC_FEATURES]
        num_arr = np.array(num_vals).reshape(1, -1)
        num_scaled = self.scaler.transform(num_arr)

        raw_soil = input_dict.get('Soilcolor', 'brown')
        clean_soil = clean_soilcolor(raw_soil)
        cat_df = pd.DataFrame([{'clean_soilcolor': clean_soil}])
        cat_ohe = self.ohe.transform(cat_df)

        return np.hstack([num_scaled, cat_ohe])

    def predict(self, input_dict: dict, model_name: str = 'Ensemble', probs=None) -> list:
        """
        Menghasilkan peringkat probabilitas kesesuaian untuk seluruh 12 komoditas.
        """
        if probs is None:
            probs = self._proba([input_dict], model_name)[0]

        ranked = []
        for idx, prob in enumerate(probs):
            crop_name = self.classes[idx]
            pct = round(prob * 100, 2)
            profile = self.crop_profiles.get(crop_name, {})

            if pct >= 30.0:
                tier = "Sangat Direkomendasikan"
                badge_color = "#10b981" # Green
            elif pct >= 12.0:
                tier = "Direkomendasikan (Alternatif Kuat)"
                badge_color = "#3b82f6" # Blue
            elif pct >= 5.0:
                tier = "Cukup Potensial (Kondisional)"
                badge_color = "#f59e0b" # Orange
            else:
                tier = "Kurang Direkomendasikan"
                badge_color = "#94a3b8" # Slate

            ranked.append({
                "crop": crop_name,
                "probability": float(prob),
                "percentage": pct,
                "tier": tier,
                "badge_color": badge_color,
                "mean_ph": profile.get("mean_ph", "-"),
                "mean_n": profile.get("mean_N", "-"),
                "mean_p": profile.get("mean_P", "-"),
                "mean_k": profile.get("mean_K", "-"),
                "rainfall_su": profile.get("mean_rainfall_summer", "-"),
                "temp_su": profile.get("mean_temp_summer_max", "-"),
            })

        ranked.sort(key=lambda x: x["percentage"], reverse=True)
        for i, item in enumerate(ranked):
            item["rank"] = i + 1

        return ranked

    def what_if_analysis(self, base_input: dict, scenario_input: dict, model_name: str = 'Ensemble') -> list:
        """
        Menghitung pergeseran peringkat dan probabilitas antara kondisi awal dan skenario what-if.
        """
        base_res = {r['crop']: r for r in self.predict(base_input, model_name)}
        scen_res = {r['crop']: r for r in self.predict(scenario_input, model_name)}

        comparison = []
        for crop in self.classes:
            b = base_res[crop]
            s = scen_res[crop]
            prob_delta = round(s['percentage'] - b['percentage'], 2)
            rank_delta = b['rank'] - s['rank']

            comparison.append({
                "crop": crop,
                "base_rank": b['rank'],
                "scen_rank": s['rank'],
                "rank_delta": rank_delta,
                "base_pct": b['percentage'],
                "scen_pct": s['percentage'],
                "prob_delta": prob_delta,
                "tier": s['tier'],
                "badge_color": s['badge_color']
            })

        comparison.sort(key=lambda x: x["scen_rank"])
        return comparison

    def batch_predict(self, df_input: pd.DataFrame, model_name: str = 'Ensemble') -> pd.DataFrame:
        """
        Inference untuk banyak baris data sekaligus (batch prediction).
        """
        results = []
        rows = [row.to_dict() for _, row in df_input.iterrows()]
        for row_dict, probs in zip(rows, self._proba(rows, model_name)):
            ranked = self.predict(row_dict, model_name, probs)
            top1 = ranked[0]
            top2 = ranked[1]
            top3 = ranked[2]
            results.append({
                "Rekomendasi_Utama": top1['crop'],
                "Kesesuaian_Utama (%)": top1['percentage'],
                "Alternatif_2": top2['crop'],
                "Kesesuaian_Alt2 (%)": top2['percentage'],
                "Alternatif_3": top3['crop'],
                "Kesesuaian_Alt3 (%)": top3['percentage'],
            })
        return pd.concat([df_input.reset_index(drop=True), pd.DataFrame(results)], axis=1)

_predictor_instance = None
def get_predictor():
    global _predictor_instance
    if _predictor_instance is None:
        _predictor_instance = CropPredictor()
    return _predictor_instance
