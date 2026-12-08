"""
Module Analisis Sensitivitas SPK Rekomendasi Tanaman
Menguji kestabilan peringkat (Ranking Stability) rekomendasi tanaman
terhadap fluktuasi parameter tunggal secara kontinu.
"""

import numpy as np
import pandas as pd
from predictor import get_predictor

def run_sensitivity_sweep(base_input: dict, target_param: str, min_val: float, max_val: float, steps: int = 15, model_name: str = 'Ensemble'):
    """
    Melakukan parameter sweep untuk menguji sensitivitas model terhadap perubahan 1 parameter.
    Mengembalikan data kurva probabilitas komoditas serta titik pergantian peringkat 1 (switching points).
    """
    predictor = get_predictor()
    val_range = np.linspace(min_val, max_val, steps)

    history = []
    top1_history = []

    for val in val_range:
        current_input = dict(base_input)
        current_input[target_param] = float(val)

        ranked = predictor.predict(current_input, model_name=model_name)
        prob_map = {r['crop']: r['percentage'] for r in ranked}
        prob_map[target_param] = round(float(val), 2)
        history.append(prob_map)

        top1 = ranked[0]
        top1_history.append({
            "param_value": round(float(val), 2),
            "top_crop": top1['crop'],
            "probability": top1['percentage']
        })

    df_sweep = pd.DataFrame(history)

    # Identifikasi Switching Points (Titik Kritis Perubahan Peringkat 1)
    switching_points = []
    current_winner = top1_history[0]['top_crop']
    for idx in range(1, len(top1_history)):
        if top1_history[idx]['top_crop'] != current_winner:
            switching_points.append({
                "from_crop": current_winner,
                "to_crop": top1_history[idx]['top_crop'],
                "at_value": top1_history[idx]['param_value']
            })
            current_winner = top1_history[idx]['top_crop']

    return {
        "sweep_df": df_sweep,
        "switching_points": switching_points,
        "is_stable": len(switching_points) == 0,
        "top_crops": list(set(d['top_crop'] for d in top1_history))
    }
