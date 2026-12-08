"""
=============================================================================
SISTEM PENDUKUNG KEPUTUSAN (DSS) REKOMENDASI TANAMAN
Berdasarkan Karakteristik Tanah dan Kondisi Cuaca Menggunakan Machine Learning
=============================================================================
Program Studi Sains Data - Fakultas Teknologi Informasi dan Sains Data (FATISDA)
Universitas Sebelas Maret (UNS) 2026
"""

import sys
import os

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(ROOT_DIR, 'src')
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import io
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from config import APP_TITLE, APP_SUBTITLE, CROP_DETAILS, PRESET_SCENARIOS
from preprocessing import NUMERIC_FEATURES, FEATURE_DESCRIPTIONS, SOIL_COLOR_CATEGORIES
from predictor import get_predictor
from sensitivity import run_sensitivity_sweep
from ui_components import (
    inject_custom_css, render_recommendation_card,
    plot_probability_bar, plot_confusion_matrix,
    plot_feature_importance_comparison, plot_what_if_shift
)

st.set_page_config(
    page_title=APP_TITLE,
    layout="wide",
    initial_sidebar_state="auto"
)

inject_custom_css()

@st.cache_resource
def load_cached_predictor():
    return get_predictor()

predictor = load_cached_predictor()

# =============================================================================
# SIDEBAR
# =============================================================================
with st.sidebar:
    st.markdown(
        "<div class='brand-name'>AgroDecide</div><div class='brand-sub'>SPK rekomendasi tanaman<br>Sains Data FATISDA UNS</div>",
        unsafe_allow_html=True
    )
    st.divider()

    menu = st.radio(
        "Modul sistem",
        [
            "Rekomendasi Keputusan (DGMS)",
            "Simulasi Taktis (What-If)",
            "Analisis Sensitivitas",
            "Evaluasi Model (MBMS)",
            "Manajemen Data (DBMS)",
            "Katalog Komoditas"
        ],
        index=0
    )

    st.divider()
    selected_model = st.selectbox(
        "Model yang dipakai",
        ["Ensemble (Rekomendasi)", "XGBoost", "Random Forest"],
        index=0
    )
    model_key = selected_model.replace(" (Rekomendasi)", "")
    metric_key = {"Ensemble": "ensemble_metrics", "XGBoost": "xgb_metrics", "Random Forest": "rf_metrics"}[model_key]

    st.divider()
    st.markdown(
        "<div class='team'><b>TBP SPK 2026</b><br>Alfansyah Putra Raja D. (L0223003)<br>"
        "Asyifa Nur Fadhilah (L0223004)<br>Salsabila Sekar Nadia (L0223041)</div>",
        unsafe_allow_html=True
    )


# =============================================================================
# MODUL 1: REKOMENDASI KEPUTUSAN (DGMS)
# =============================================================================
if menu == "Rekomendasi Keputusan (DGMS)":
    st.title("Rekomendasi Tanaman")
    st.caption("Penentuan kesesuaian komoditas pertanian berbasis 28 variabel tanah dan cuaca musiman menggunakan model machine learning.")
    st.divider()

    st.markdown("#### 1. Parameter Lahan dan Cuaca")

    col_pre, col_spacer = st.columns([2, 1])
    with col_pre:
        preset_choice = st.selectbox(
            "Template Profil Lahan:",
            ["Pilih Profil Lahan..."] + list(PRESET_SCENARIOS.keys())
        )

    defaults = {}
    if preset_choice in PRESET_SCENARIOS:
        defaults = PRESET_SCENARIOS[preset_choice]
    else:
        for feat in NUMERIC_FEATURES:
            defaults[feat] = round(predictor.stats[feat]["median"], 2)
        defaults["Soilcolor"] = "brown"

    tab_soil, tab_climate, tab_env = st.tabs([
        "Karakteristik dan Nutrisi Tanah",
        "Iklim dan Cuaca Musiman",
        "Atmosfer dan Hidrologi"
    ])

    user_input = {}

    with tab_soil:
        col_s1, col_s2, col_s3 = st.columns(3)
        with col_s1:
            user_input["Soilcolor"] = st.selectbox(
                "Warna Fisik Tanah (Soilcolor):",
                SOIL_COLOR_CATEGORIES,
                index=SOIL_COLOR_CATEGORIES.index(defaults.get("Soilcolor", "brown"))
            )
            user_input["Ph"] = st.slider(
                "Derajat Keasaman Tanah (pH):",
                min_value=4.0, max_value=8.5,
                value=float(defaults.get("Ph", 6.2)),
                step=0.1
            )
        with col_s2:
            user_input["N"] = st.slider(
                "Nitrogen Tanah (%):",
                min_value=0.0, max_value=0.70,
                value=float(defaults.get("N", 0.18)),
                step=0.01
            )
            user_input["P"] = st.number_input(
                "Fosfor P (mg/kg):",
                min_value=0.0, max_value=800.0,
                value=float(defaults.get("P", 12.0)),
                step=1.0
            )
        with col_s3:
            user_input["K"] = st.number_input(
                "Kalium K (mg/kg):",
                min_value=30.0, max_value=2200.0,
                value=float(defaults.get("K", 320.0)),
                step=10.0
            )
            user_input["Zn"] = st.number_input(
                "Seng / Zinc (mg/kg):",
                min_value=0.1, max_value=45.0,
                value=float(defaults.get("Zn", 1.8)),
                step=0.1
            )
            user_input["S"] = st.number_input(
                "Sulfur / Belerang (mg/kg):",
                min_value=0.0, max_value=120.0,
                value=float(defaults.get("S", 11.5)),
                step=0.5
            )

    with tab_climate:
        st.caption("Empat periode musiman: Winter (W), Spring (Sp), Summer (Su), Autumn (Au)")
        c1, c2, c3, c4 = st.columns(4)
        seasons = [
            ("Winter (W)", "W", c1),
            ("Spring (Sp)", "Sp", c2),
            ("Summer (Su)", "Su", c3),
            ("Autumn (Au)", "Au", c4)
        ]
        for name, code, col in seasons:
            with col:
                st.markdown(f"**Musim: {name}**")
                user_input[f"T2M_MAX-{code}"] = st.number_input(
                    f"Suhu Maks (°C) {code}:",
                    min_value=8.0, max_value=35.0,
                    value=float(defaults.get(f"T2M_MAX-{code}", 25.0)),
                    step=0.5
                )
                user_input[f"T2M_MIN-{code}"] = st.number_input(
                    f"Suhu Min (°C) {code}:",
                    min_value=1.0, max_value=20.0,
                    value=float(defaults.get(f"T2M_MIN-{code}", 8.0)),
                    step=0.5
                )
                user_input[f"PRECTOTCORR-{code}"] = st.number_input(
                    f"Curah Hujan (mm) {code}:",
                    min_value=0.0, max_value=25.0,
                    value=float(defaults.get(f"PRECTOTCORR-{code}", 5.0)),
                    step=0.5
                )
                user_input[f"QV2M-{code}"] = st.number_input(
                    f"Kelembapan 2m (g/kg) {code}:",
                    min_value=5.0, max_value=15.0,
                    value=float(defaults.get(f"QV2M-{code}", 9.0)),
                    step=0.2
                )

    with tab_env:
        col_e1, col_e2, col_e3 = st.columns(3)
        with col_e1:
            user_input["GWETTOP"] = st.slider(
                "Indeks Kebasahan Tanah Atas (GWETTOP):",
                min_value=0.40, max_value=0.90,
                value=float(defaults.get("GWETTOP", 0.71)),
                step=0.01
            )
            user_input["CLOUD_AMT"] = st.slider(
                "Tutupan Awan Rata-rata (%):",
                min_value=0.0, max_value=100.0,
                value=float(defaults.get("CLOUD_AMT", 51.5)),
                step=0.5
            )
        with col_e2:
            user_input["PS"] = st.number_input(
                "Tekanan Udara Permukaan (kPa):",
                min_value=70.0, max_value=90.0,
                value=float(defaults.get("PS", 78.4)),
                step=0.2
            )
            user_input["WD10M"] = st.number_input(
                "Arah Angin Rata-rata 10m (°):",
                min_value=0.0, max_value=360.0,
                value=float(defaults.get("WD10M", 71.5)),
                step=5.0
            )
        with col_e3:
            user_input["WS2M_RANGE"] = st.number_input(
                "Rentang Kecepatan Angin 2m (m/s):",
                min_value=2.0, max_value=50.0,
                value=float(defaults.get("WS2M_RANGE", 8.2)),
                step=0.5
            )

    st.markdown("<br>", unsafe_allow_html=True)

    ranked_results = predictor.predict(user_input, model_name=model_key)
    top_1 = ranked_results[0]
    top_2 = ranked_results[1]
    top_3 = ranked_results[2]
    crop_info = CROP_DETAILS.get(top_1["crop"], {})

    st.markdown("#### 2. Hasil Rekomendasi Komoditas")

    # Render card rekomendasi utama dengan foto 1:1 proporsional di kiri
    render_recommendation_card(top_1, crop_info, user_input["Ph"], model_key)

    col_chart, col_alt = st.columns([1, 1.15])

    with col_chart:
        fig_prob = plot_probability_bar(ranked_results, top_n=8)
        st.plotly_chart(fig_prob, use_container_width=True)

    with col_alt:
        st.markdown("##### Alternatif Peringkat Komoditas")
        df_rank = pd.DataFrame(ranked_results)[["rank", "crop", "percentage", "tier"]]
        df_rank.columns = ["Rank", "Komoditas", "Kesesuaian (%)", "Status Rekomendasi"]

        st.dataframe(
            df_rank.style.format({"Kesesuaian (%)": "{:.2f}%"}),
            use_container_width=True,
            hide_index=True,
            height=340
        )

    st.markdown("##### Pertimbangan Sebelum Memutuskan (Top 3)")
    report = predictor.metrics[metric_key]["classification_report"]
    for col, item in zip(st.columns(3), ranked_results[:3]):
        info = CROP_DETAILS.get(item["crop"], {})
        profile = predictor.crop_profiles[item["crop"]]
        precision = report[item["crop"]]["precision"]
        with col, st.container(border=True):
            st.markdown(f"**{item['rank']}. {item['crop']}** ({item['percentage']:.1f}%)")
            st.markdown(
                f"Ketepatan model pada data uji: **{precision:.0%}** dari prediksi {item['crop']} terbukti benar "
                f"(diuji pada {report[item['crop']]['support']:.0f} sampel {item['crop']})."
            )
            ph_note = "di dalam" if profile["min_ph"] <= user_input["Ph"] <= profile["max_ph"] else "**di luar**"
            st.markdown(
                f"pH input {user_input['Ph']:.1f} berada {ph_note} rentang data {item['crop']} "
                f"({profile['min_ph']} sampai {profile['max_ph']})."
            )
            st.markdown(f"Jika dipilih: {info.get('management', '-')}")
            if precision < 0.4:
                st.warning("Prediksi untuk komoditas ini sering keliru. Verifikasi di lapangan.")

    st.divider()
    col_rep1, col_rep2 = st.columns([2, 1])
    with col_rep1:
        st.markdown("##### Ekspor Ringkasan Rekomendasi")
        st.caption("Unduh berkas teks untuk dokumentasi pengambilan keputusan.")
    with col_rep2:
        report_text = f"""SISTEM PENDUKUNG KEPUTUSAN REKOMENDASI TANAMAN
FATISDA UNIVERSITAS SEBELAS MARET (2026)
-------------------------------------------------------
Model Inferensi : {model_key}
Profil Lahan    : {preset_choice if preset_choice != 'Pilih Profil Lahan...' else 'Input Manual'}
Warna Tanah     : {user_input['Soilcolor']}
pH Tanah        : {user_input['Ph']}
Unsur Hara      : N={user_input['N']}%, P={user_input['P']} mg/kg, K={user_input['K']} mg/kg

HASIL REKOMENDASI (TOP 3):
1. {top_1['crop']} ({crop_info.get('id_name', top_1['crop'])}) - Kesesuaian: {top_1['percentage']:.2f}% [{top_1['tier']}]
2. {top_2['crop']} - Kesesuaian: {top_2['percentage']:.2f}% [{top_2['tier']}]
3. {top_3['crop']} - Kesesuaian: {top_3['percentage']:.2f}% [{top_3['tier']}]

CATATAN AGRONOMI:
- Nilai Ekonomis: {crop_info.get('economic_val', '-')}
- Pengelolaan   : {crop_info.get('management', '-')}
-------------------------------------------------------
"""
        st.download_button(
            label="Unduh Berkas Ringkasan (.txt)",
            data=report_text,
            file_name="Rekomendasi_Tanaman.txt",
            mime="text/plain",
            use_container_width=True
        )


# =============================================================================
# MODUL 2: SIMULASI TAKTIS & WHAT-IF
# =============================================================================
elif menu == "Simulasi Taktis (What-If)":
    st.title("Simulasi Taktis (What-If Analysis)")
    st.markdown("Uji skenario perubahan parameter kasuistik terhadap stabilitas urutan rekomendasi komoditas.")
    st.divider()

    st.markdown("##### 1. Kondisi Awal (Baseline)")
    base_scenario = st.selectbox(
        "Pilih Basis Data Lahan:",
        list(PRESET_SCENARIOS.keys())
    )
    base_input = dict(PRESET_SCENARIOS[base_scenario])

    st.markdown("##### 2. Penyesuaian Variabel Skenario")
    st.caption("Pilih skenario cepat di bawah atau geser slider parameter untuk mensimulasikan perubahan:")

    if "wi_ph" not in st.session_state: st.session_state["wi_ph"] = 0.0
    if "wi_n" not in st.session_state: st.session_state["wi_n"] = 0.0
    if "wi_p" not in st.session_state: st.session_state["wi_p"] = 0.0
    if "wi_rain" not in st.session_state: st.session_state["wi_rain"] = 0
    if "wi_temp" not in st.session_state: st.session_state["wi_temp"] = 0.0
    if "wi_gw" not in st.session_state: st.session_state["wi_gw"] = 0.0

    b1, b2, b3, b4 = st.columns(4)
    if b1.button("Kemarau Panas (-40% Hujan, +3°C)", use_container_width=True):
        st.session_state["wi_rain"] = -40
        st.session_state["wi_temp"] = 3.0
        st.rerun()
    if b2.button("Pemupukan NPK (+0.08% N, +30 P)", use_container_width=True):
        st.session_state["wi_n"] = 0.08
        st.session_state["wi_p"] = 30.0
        st.rerun()
    if b3.button("Pengapuran Lahan (+1.0 pH)", use_container_width=True):
        st.session_state["wi_ph"] = 1.0
        st.rerun()
    if b4.button("Reset ke Baseline (Delta 0)", use_container_width=True):
        st.session_state["wi_ph"] = 0.0
        st.session_state["wi_n"] = 0.0
        st.session_state["wi_p"] = 0.0
        st.session_state["wi_rain"] = 0
        st.session_state["wi_temp"] = 0.0
        st.session_state["wi_gw"] = 0.0
        st.rerun()

    c_w1, c_w2, c_w3, c_w4 = st.columns(4)

    scenario_input = dict(base_input)

    with c_w1:
        st.markdown("**Tanah dan Nutrisi**")
        delta_ph = st.slider("Delta pH Tanah:", -2.0, 2.0, key="wi_ph", step=0.1)
        delta_n = st.slider("Delta Nitrogen (%):", -0.15, 0.15, key="wi_n", step=0.01)
        delta_p = st.slider("Delta Fosfor P (mg/kg):", -20.0, 50.0, key="wi_p", step=5.0)
        scenario_input["Ph"] = float(np.clip(base_input["Ph"] + delta_ph, 4.0, 8.5))
        scenario_input["N"] = float(np.clip(base_input["N"] + delta_n, 0.001, 0.70))
        scenario_input["P"] = float(np.clip(base_input["P"] + delta_p, 0.0, 800.0))

    with c_w2:
        st.markdown("**Curah Hujan Musiman**")
        rain_factor = st.slider("Fluktuasi Hujan Summer:", -80, 100, key="wi_rain", step=5, format="%d%%")
        rain_mult = 1.0 + (rain_factor / 100.0)
        scenario_input["PRECTOTCORR-Su"] = float(np.clip(base_input["PRECTOTCORR-Su"] * rain_mult, 0.0, 25.0))
        st.caption(f"Hujan Summer: {base_input['PRECTOTCORR-Su']:.1f} mm -> **{scenario_input['PRECTOTCORR-Su']:.1f} mm**")

    with c_w3:
        st.markdown("**Suhu Udara**")
        delta_temp = st.slider("Delta Suhu Maksimal (°C):", -5.0, 5.0, key="wi_temp", step=0.5)
        scenario_input["T2M_MAX-Su"] = float(np.clip(base_input["T2M_MAX-Su"] + delta_temp, 15.0, 35.0))
        scenario_input["T2M_MAX-Sp"] = float(np.clip(base_input["T2M_MAX-Sp"] + delta_temp, 15.0, 35.0))
        st.caption(f"Suhu Summer: {base_input['T2M_MAX-Su']:.1f} °C -> **{scenario_input['T2M_MAX-Su']:.1f} °C**")

    with c_w4:
        st.markdown("**Kebasahan Tanah**")
        delta_gw = st.slider("Delta GWETTOP:", -0.20, 0.20, key="wi_gw", step=0.02)
        scenario_input["GWETTOP"] = float(np.clip(base_input["GWETTOP"] + delta_gw, 0.45, 0.85))
        st.caption(f"GWETTOP: {base_input['GWETTOP']:.2f} -> **{scenario_input['GWETTOP']:.2f}**")

    comparison = predictor.what_if_analysis(base_input, scenario_input, model_name=model_key)
    top_scen = comparison[0]
    has_changes = any(abs(c["prob_delta"]) > 0.05 for c in comparison)

    st.markdown("##### 3. Hasil Komparasi Skenario")

    if not has_changes:
        st.info("Kondisi skenario saat ini identik dengan baseline (seluruh delta parameter bernilai 0.0). Geser slider di atas atau klik salah satu tombol skenario cepat untuk mengamati pergeseran probabilitas rekomendasi.")

    kpi1, kpi2, kpi3 = st.columns(3)
    with kpi1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Peringkat 1 Skenario</div>
            <div class="metric-value">{top_scen['crop']}</div>
            <div class="metric-delta" style="color: {('#1f6b45' if top_scen['prob_delta'] >= 0 else '#a32d1f') if has_changes else '#4d5c52'};">
                {top_scen['scen_pct']:.1f}% ({top_scen['prob_delta']:+.1f}% dari baseline)
            </div>
        </div>
        """, unsafe_allow_html=True)
    with kpi2:
        top_gainer = max(comparison, key=lambda x: x['prob_delta'])
        gainer_val = f"+{top_gainer['prob_delta']:.1f}% (Rank {top_gainer['base_rank']} -> {top_gainer['scen_rank']})" if has_changes else "Tidak ada perubahan (0.0%)"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Kenaikan Probabilitas Terbesar</div>
            <div class="metric-value">{top_gainer['crop'] if has_changes else '-'}</div>
            <div class="metric-delta" style="color: {'#1f6b45' if has_changes else '#4d5c52'};">
                {gainer_val}
            </div>
        </div>
        """, unsafe_allow_html=True)
    with kpi3:
        top_loser = min(comparison, key=lambda x: x['prob_delta'])
        loser_val = f"{top_loser['prob_delta']:.1f}% (Rank {top_loser['base_rank']} -> {top_loser['scen_rank']})" if has_changes else "Tidak ada perubahan (0.0%)"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Penurunan Terbesar</div>
            <div class="metric-value">{top_loser['crop'] if has_changes else '-'}</div>
            <div class="metric-delta" style="color: {'#a32d1f' if has_changes else '#4d5c52'};">
                {loser_val}
            </div>
        </div>
        """, unsafe_allow_html=True)

    col_w_chart, col_w_table = st.container(), st.container()
    with col_w_chart:
        fig_shift = plot_what_if_shift(comparison)
        st.plotly_chart(fig_shift, use_container_width=True)

    with col_w_table:
        st.markdown("##### Tabel Perbandingan Pergeseran")
        df_comp = pd.DataFrame(comparison)[[
            "crop", "base_rank", "scen_rank", "rank_delta", "base_pct", "scen_pct", "prob_delta"
        ]]
        df_comp.columns = ["Komoditas", "Rank Awal", "Rank Baru", "Pergeseran", "Awal (%)", "Baru (%)", "Delta (%)"]

        st.dataframe(
            df_comp.style.format({"Awal (%)": "{:.1f}%", "Baru (%)": "{:.1f}%", "Delta (%)": "{:+.1f}%"}),
            use_container_width=True,
            hide_index=True,
            height=458
        )


# =============================================================================
# MODUL 3: ANALISIS SENSITIVITAS
# =============================================================================
elif menu == "Analisis Sensitivitas":
    st.title("Analisis Sensitivitas dan Stabilitas Peringkat")
    st.markdown("Evaluasi ketahanan urutan rekomendasi komoditas terhadap fluktuasi satu parameter lingkungan secara bertahap.")
    st.divider()

    col_p1, col_p2, col_p3 = st.columns(3)
    with col_p1:
        sens_param = st.selectbox(
            "Variabel Pengujian:",
            ["Ph", "N", "P", "K", "PRECTOTCORR-Su", "T2M_MAX-Su", "GWETTOP", "PS"],
            format_func=lambda x: f"{x} - {FEATURE_DESCRIPTIONS.get(x, x)}"
        )
    with col_p2:
        stat = predictor.stats[sens_param]
        min_sweep = st.number_input("Batas Bawah:", value=float(stat["min"]))
        max_sweep = st.number_input("Batas Atas:", value=float(stat["max"]))
    with col_p3:
        sens_preset = st.selectbox("Profil Acuan Lahan:", list(PRESET_SCENARIOS.keys()))
        base_s_input = dict(PRESET_SCENARIOS[sens_preset])

    sweep_res = run_sensitivity_sweep(
        base_s_input, sens_param, min_sweep, max_sweep, steps=20, model_name=model_key
    )

    df_sw = sweep_res["sweep_df"]
    switch_pts = sweep_res["switching_points"]

    if not sweep_res["is_stable"]:
        st.warning(f"Ditemukan {len(switch_pts)} titik pergantian peringkat 1 (switching points) pada rentang pengujian.")
        for p in switch_pts:
            st.info(f"Titik peralihan pada {sens_param} = {p['at_value']}: Rekomendasi utama berubah dari {p['from_crop']} menjadi {p['to_crop']}.")

    fig_sens = go.Figure()
    top_crops_tracked = list(set([c for c in sweep_res["top_crops"] + ["Teff", "Maize", "Wheat", "Barley"] if c in df_sw.columns]))[:6]

    for c in top_crops_tracked:
        fig_sens.add_trace(go.Scatter(
            x=df_sw[sens_param],
            y=df_sw[c],
            mode='lines+markers',
            name=c,
            hovertemplate=f"<b>{c}</b><br>{sens_param}: %{{x}}<br>Kesesuaian: %{{y:.2f}}%<extra></extra>"
        ))

    fig_sens.update_layout(
        title=f"<b>Kurva Sensitivitas Kesesuaian Komoditas terhadap Nilai {FEATURE_DESCRIPTIONS.get(sens_param, sens_param)}</b>",
        xaxis=dict(title=f"{sens_param} ({FEATURE_DESCRIPTIONS.get(sens_param, '')})"),
        yaxis=dict(title="Probabilitas Kesesuaian (%)"),
        height=480,
        legend=dict(orientation="h", y=-0.22, x=0),
        margin=dict(l=10, r=20, t=50, b=10),
        colorway=["#1f6b45", "#b9822f", "#2f5d8a", "#9c4a3c", "#6b5b95", "#4d5c52"],
        plot_bgcolor='#ffffff',
        font=dict(family="Plus Jakarta Sans")
    )
    st.plotly_chart(fig_sens, use_container_width=True)


# =============================================================================
# EVALUASI MODEL (MBMS)
# =============================================================================
elif menu == "Evaluasi Model (MBMS)":
    st.title("Evaluasi Model")
    st.markdown("Hasil pengujian pada 20% data yang tidak dipakai saat pelatihan, ditambah 5-fold cross-validation.")
    st.divider()

    models = {
        "Ensemble": predictor.metrics["ensemble_metrics"],
        "XGBoost": predictor.metrics["xgb_metrics"],
        "Random Forest": predictor.metrics["rf_metrics"]
    }
    metric_rows = {
        "Accuracy": "accuracy", "Balanced Accuracy": "balanced_accuracy",
        "Macro Precision": "macro_precision", "Macro Recall": "macro_recall",
        "Macro F1": "macro_f1", "Weighted F1": "weighted_f1",
        "CV Accuracy (rata-rata)": "cv_accuracy_mean", "CV Macro F1 (rata-rata)": "cv_f1_mean"
    }

    st.markdown("##### 1. Perbandingan Metrik")
    df_metrics = pd.DataFrame(
        {name: [m[key] * 100 for key in metric_rows.values()] for name, m in models.items()},
        index=list(metric_rows.keys())
    )
    st.dataframe(df_metrics.style.format("{:.1f}%"), use_container_width=True)

    ens_m, rf_m, xgb_m = models["Ensemble"], models["Random Forest"], models["XGBoost"]
    macro_best = max(models, key=lambda n: models[n]["macro_f1"])
    st.markdown(
        f"Ensemble (Random Forest, ExtraTrees, XGBoost) dipakai sebagai model utama karena Accuracy "
        f"({ens_m['accuracy']:.1%}) dan Weighted F1 ({ens_m['weighted_f1']:.3f}) tertinggi. "
        f"Untuk Macro F1, yang tertinggi **{macro_best}** ({models[macro_best]['macro_f1']:.3f}), "
        f"sedangkan Ensemble {ens_m['macro_f1']:.3f}: komoditas dengan data sedikit lebih sering terlewat."
    )
    st.caption("XGBoost dan Random Forest dilatih dengan SMOTE. Ensemble dilatih tanpa SMOTE dengan 7 fitur turunan. Cross-validation semuanya tanpa SMOTE.")
    st.warning(
        "Akurasi model masih sekitar 50% pada data uji. Gunakan hasil rekomendasi sebagai "
        "bahan pertimbangan awal, lalu periksa kondisi lahan sebelum memutuskan."
    )

    st.markdown(f"##### 2. Rincian per Komoditas ({model_key})")
    st.caption("Ganti model lewat pilihan di sidebar. Support adalah jumlah sampel komoditas pada data uji.")
    active = models[model_key]
    df_class = pd.DataFrame(
        [active["classification_report"][c] for c in predictor.classes], index=predictor.classes
    )
    df_class.columns = ["Precision", "Recall", "F1-score", "Support"]
    st.dataframe(
        df_class.style.format({"Precision": "{:.2f}", "Recall": "{:.2f}", "F1-score": "{:.2f}", "Support": "{:.0f}"}),
        use_container_width=True, height=458
    )

    st.markdown("##### 3. Confusion Matrix")
    st.plotly_chart(
        plot_confusion_matrix(active["confusion_matrix"], predictor.classes, f"Confusion Matrix {model_key}"),
        use_container_width=True
    )

    st.markdown("##### 4. Bobot Fitur (Feature Importance)")
    st.caption(
        "Menggambarkan seberapa besar model memakai tiap fitur, bukan arah pengaruhnya. Nilai diskalakan terhadap "
        "fitur teratas tiap model. Batang yang kosong berarti fitur itu di luar 12 besar model tersebut."
    )
    st.plotly_chart(
        plot_feature_importance_comparison(rf_m["feature_importance"], xgb_m["feature_importance"]),
        use_container_width=True
    )


# =============================================================================
# MODUL 4: MANAJEMEN DATA (DBMS)
# =============================================================================
elif menu == "Manajemen Data (DBMS)":
    st.title("Manajemen Data dan Prediksi Massal")
    st.markdown("Akses dataset historis 3.867 observasi agro-klimatik dan modul inferensi massal berkas tabular.")
    st.divider()

    tab_explore, tab_batch = st.tabs(["Eksplorasi Dataset", "Batch Prediction (CSV)"])

    with tab_explore:
        df_clean = pd.read_csv(os.path.join(os.path.dirname(__file__), 'data', 'cleaned_data.csv'))

        kpi_d1, kpi_d2, kpi_d3, kpi_d4 = st.columns(4)
        kpi_d1.metric("Total Sampel Lahan", f"{len(df_clean):,}".replace(",", "."))
        kpi_d2.metric("Jumlah Fitur", len(NUMERIC_FEATURES) + 1)
        kpi_d3.metric("Jumlah Komoditas", df_clean['label'].nunique())
        kpi_d4.metric("Kategori Warna Tanah", df_clean['clean_soilcolor'].nunique())

        selected_crop_filter = st.multiselect("Filter Komoditas:", options=df_clean['label'].unique(), default=[])
        df_view = df_clean[df_clean['label'].isin(selected_crop_filter)] if selected_crop_filter else df_clean

        st.dataframe(df_view.head(100), use_container_width=True, height=350)

        csv_bytes = df_clean.to_csv(index=False).encode('utf-8')
        st.download_button(
            "Unduh Dataset Terstandarisasi (.csv)",
            data=csv_bytes,
            file_name="Cleaned_Crop_Recommendation_Data.csv",
            mime="text/csv"
        )

    with tab_batch:
        st.markdown("##### Unggah Berkas CSV untuk Prediksi Massal")
        uploaded_file = st.file_uploader("Pilih file CSV:", type=["csv"])

        if uploaded_file is not None:
            df_upload = pd.read_csv(uploaded_file)
            st.write(f"Berkas terbaca: {len(df_upload)} baris.")

            if st.button("Jalankan Inferensi Massal"):
                with st.spinner("Memproses prediksi batch..."):
                    df_batch_res = predictor.batch_predict(df_upload, model_name=model_key)
                    st.success("Inferensi massal selesai.")
                    st.dataframe(df_batch_res.head(50), use_container_width=True)

                    res_csv = df_batch_res.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        "Unduh Hasil Rekomendasi Massal (.csv)",
                        data=res_csv,
                        file_name="Batch_Crop_Recommendations.csv",
                        mime="text/csv"
                    )
        else:
            st.info("Template sampel dapat diunduh untuk pengujian format kolom:")
            sample_10 = df_clean[NUMERIC_FEATURES + ["Soilcolor"]].sample(10, random_state=42)
            st.download_button(
                "Unduh Berkas Contoh Format Input (.csv)",
                data=sample_10.to_csv(index=False).encode('utf-8'),
                file_name="Template_Sample_Input.csv",
                mime="text/csv"
            )


# =============================================================================
# MODUL 5: KATALOG KOMODITAS
# =============================================================================
elif menu == "Katalog Komoditas":
    st.title("Katalog Agronomi Komoditas")
    st.markdown("Rincian 12 komoditas target dengan profil kebutuhan tanah dan iklim empiris yang dihitung dari dataset historis.")
    st.divider()

    with st.expander("Metodologi dan Sumber Acuan Parameter Komoditas", expanded=True):
        st.markdown("""
        **Bagaimana parameter kondisi ideal tiap tanaman ini diperoleh?**
        1. **Statistik Empiris Dataset (Ground Truth Lapangan):** Nilai rata-rata pH, NPK, dan iklim dihitung secara statistik deskriptif (*mean* dan modus) langsung dari subset 3.867 observasi titik lahan riil pada dataset *Ethiopian Agricultural Transformation Agency (ATA)* dan satelit iklim NASA POWER (Alemu, 2024).
        2. **Validasi Rentang Agronomi (Standar Literatur):** Rentang toleransi tanah dan iklim komoditas dikonfirmasi berdasarkan basis data agro-ekologi **FAO Ecocrop** dan pedoman teknis budidaya pertanian.
        """)

    for idx, (crop, details) in enumerate(CROP_DETAILS.items()):
        if idx % 3 == 0:
            cols = st.columns(3)
        col = cols[idx % 3]
        profile = predictor.crop_profiles.get(crop, {})
        safe_name = crop.lower().replace(' ', '_')
        img_path = os.path.join(os.path.dirname(__file__), 'assets', 'crops', f'{safe_name}.jpg')

        with col:
            with st.container(border=True):
                if os.path.exists(img_path):
                    st.image(img_path, use_container_width=True)
                st.markdown(f"<h3 style='margin:4px 0 2px 0;font-size:1.15rem;color:#13291e;font-weight:700;'>{details.get('id_name', crop)}</h3>", unsafe_allow_html=True)
                st.caption(f"{profile.get('sample_count', '-')} sampel riil ({profile.get('percentage', 0)}% populasi data)")
                st.markdown(f"<p style='font-size:0.85rem;color:#33443a;line-height:1.45;min-height:48px;'>{details.get('desc', '')}</p>", unsafe_allow_html=True)
                st.divider()
                st.markdown(
                    f"<div style='font-size:0.82rem;color:#4d5c52;line-height:1.55;'>"
                    f"<b style='color:#17231c;'>pH Rata-rata Lahan:</b> <span style='color:#1f6b45;font-weight:700;'>{profile.get('mean_ph', '-')}</span> (toleransi FAO: {details.get('optimal_ph', '-')})<br>"
                    f"<b style='color:#17231c;'>Nutrisi Rata-rata:</b> N={profile.get('mean_N', '-')}, P={profile.get('mean_P', '-')}, K={profile.get('mean_K', '-')}<br>"
                    f"<b style='color:#17231c;'>Warna Tanah Dominan:</b> {', '.join(list(profile.get('common_soils', {}).keys())[:2])}"
                    f"</div>",
                    unsafe_allow_html=True
                )

st.divider()
st.markdown("<div style='font-size: 0.8rem; color: #4d5c52;'>AgroDecide SPK Rekomendasi Tanaman - FATISDA Universitas Sebelas Maret 2026</div>", unsafe_allow_html=True)
