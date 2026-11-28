"""
UI Components dan Visualisasi SPK Rekomendasi Tanaman
Menyediakan styling, visualisasi Plotly berwarna profesional, dan kartu rekomendasi dengan foto 1:1.
"""

import os
import base64
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

def get_crop_image_base64(crop_name: str) -> str:
    """Mengambil string base64 gambar komoditas 1:1 lokal."""
    safe_name = crop_name.lower().replace(' ', '_')
    img_path = os.path.join(os.path.dirname(__file__), '..', 'assets', 'crops', f'{safe_name}.jpg')
    if os.path.exists(img_path):
        with open(img_path, 'rb') as f:
            encoded = base64.b64encode(f.read()).decode()
            return f"data:image/jpeg;base64,{encoded}"
    return ""

def inject_custom_css():
    """CSS styling modern dengan palet warna agrikultur yang hidup dan kontras tinggi."""
    css = """
    <style>
    .block-container { padding-top: 3rem; padding-bottom: 2.5rem; max-width: 1180px; }
    div[data-testid="stCaptionContainer"], div[data-testid="stCaptionContainer"] p { color: #4d5c52; opacity: 1; }

    /* Navigasi sidebar: baris penuh, penanda aktif lewat latar, bobot huruf, dan garis tepi */
    section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 2px; width: 100%; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label {
        width: 100%; min-height: 44px; margin: 0; padding: 8px 12px; align-items: center;
        border-radius: 8px; border: 1px solid transparent; cursor: pointer;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover { background: #1d3a2b; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) { background: #2a4d39; border-color: #8fd0a6; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p { font-weight: 700; }
    section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:focus-visible) { outline: 2px solid #8fd0a6; outline-offset: 2px; }

    .brand-name { font-size: 1.35rem; font-weight: 800; color: #ffffff; letter-spacing: -0.01em; }
    .brand-sub { font-size: 0.8rem; color: #b7ccbd; line-height: 1.4; }
    .team { font-size: 0.78rem; color: #b7ccbd; line-height: 1.6; }

    /* Garis ukur di bawah judul halaman, motif yang berulang di setiap modul */
    div[data-testid="stMainBlockContainer"] h1 { letter-spacing: -0.02em; padding-bottom: 0.35rem; }
    div[data-testid="stMainBlockContainer"] h1::after {
        content: ""; display: block; width: 72px; height: 5px; margin-top: 10px; background: #1f6b45;
    }

    div[data-testid="stTabs"] div[role="tabpanel"], div[data-testid="stPlotlyChart"], div[data-testid="stExpander"] {
        background: #ffffff; border: 1px solid #d9ded4; border-radius: 8px;
    }
    div[data-testid="stTabs"] div[role="tabpanel"] { padding: 16px 18px; }
    div[data-testid="stPlotlyChart"] { overflow: hidden; }

    .metric-card { background: #ffffff; border: 1px solid #d9ded4; border-radius: 8px; padding: 14px 16px; height: 100%; }
    .metric-label { font-size: 0.82rem; color: #4d5c52; font-weight: 600; }
    .metric-value { font-size: 1.5rem; font-weight: 800; color: #17231c; margin-top: 2px; }
    .metric-delta { font-size: 0.82rem; font-weight: 600; margin-top: 2px; }

    .result-hero { background: #13291e; border-radius: 10px; padding: 22px 24px; margin-bottom: 4px; }
    .result-hero div { color: #e1eae3; }
    .result-hero .rank { font-size: 0.85rem; color: #b7ccbd; font-weight: 600; }
    .result-hero .name { font-size: 1.9rem; font-weight: 800; color: #ffffff; line-height: 1.2; margin: 4px 0 8px; }
    .result-hero .desc { font-size: 0.92rem; line-height: 1.55; max-width: 62ch; }
    .result-hero .score { font-size: 3rem; font-weight: 800; color: #ffffff; line-height: 1; font-variant-numeric: tabular-nums; margin-top: 14px; }
    .result-hero .meter { height: 8px; background: #35523f; margin: 10px 0 6px; }
    .result-hero .meter span { display: block; height: 100%; background: #8fd0a6; }
    .result-hero .note { font-size: 0.8rem; color: #b7ccbd; }

    div[data-testid="stButton"] button { min-height: 52px; }
    div[data-testid="stButton"] button p { white-space: normal; overflow: visible; text-overflow: clip; line-height: 1.35; }

    div[data-testid="stImage"] img { aspect-ratio: 1 / 1; object-fit: cover; border-radius: 8px; }

    @media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

def render_recommendation_card(top_crop_item: dict, crop_info: dict, user_ph: float, model_key: str):
    """Menampilkan card rekomendasi utama dengan gambar 1:1 di kiri dan aksen warna hijau emerald."""
    safe_name = top_crop_item["crop"].lower().replace(' ', '_')
    img_path = os.path.join(os.path.dirname(__file__), '..', 'assets', 'crops', f'{safe_name}.jpg')

    pct = top_crop_item['percentage']
    with st.container(border=True):
        col_img, col_body = st.columns([1, 3], gap="medium")

        with col_img:
            if os.path.exists(img_path):
                st.image(img_path, use_container_width=True)

        with col_body:
            st.markdown(
                f"<div class='result-hero'>"
                f"<div class='rank'>Peringkat 1 · {top_crop_item['tier']}</div>"
                f"<div class='name'>{crop_info.get('id_name', top_crop_item['crop'])}</div>"
                f"<div class='desc'>{crop_info.get('desc', '')}</div>"
                f"<div class='score'>{pct:.1f}%</div>"
                f"<div class='meter'><span style='width:{pct:.1f}%'></span></div>"
                f"<div class='note'>Skor kesesuaian menurut model {model_key}, bukan peluang keberhasilan panen.</div>"
                f"</div>",
                unsafe_allow_html=True
            )

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f"**Nilai ekonomis**\n\n{crop_info.get('economic_val', '-')}")
        with c2:
            st.markdown(f"**Catatan budidaya**\n\n{crop_info.get('management', '-')}")
        with c3:
            st.markdown(f"**Rentang pH ideal**\n\n{crop_info.get('optimal_ph', '-')} (input Anda: **{user_ph:.1f}**)")

def plot_probability_bar(ranked_crops: list, top_n: int = 8):
    """Diagram batang horizontal dengan gradasi warna hijau emerald, biru safir, dan slate."""
    df_plot = pd.DataFrame(ranked_crops[:top_n]).sort_values(by="percentage", ascending=True)

    colors = []
    n = len(df_plot)
    for i in range(n):
        if i == n - 1:
            colors.append('#1f6b45')
        elif i >= n - 3:
            colors.append('#5f8f73')
        elif i >= n - 5:
            colors.append('#8fae9a')
        else:
            colors.append('#c3cbbf')

    fig = go.Figure(go.Bar(
        x=df_plot["percentage"],
        y=df_plot["crop"],
        orientation='h',
        marker=dict(
            color=colors,
            line=dict(color='rgba(255, 255, 255, 0.8)', width=1.5)
        ),
        text=df_plot["percentage"].apply(lambda v: f"{v:.1f}%"),
        textposition='outside',
        textfont=dict(size=12, family="Plus Jakarta Sans", color="#0f172a", weight="bold"),
        hovertemplate="<b>%{y}</b><br>Kesesuaian: %{x:.2f}%<extra></extra>"
    ))

    fig.update_layout(
        title=f"<b>Peringkat Kesesuaian Komoditas (Top {top_n})</b>",
        xaxis=dict(title="Skor Probabilitas Kesesuaian (%)", range=[0, max(df_plot["percentage"].max() * 1.25, 25)]),
        yaxis=dict(title=""),
        height=380,
        margin=dict(l=10, r=30, t=40, b=25),
        plot_bgcolor='#ffffff',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Plus Jakarta Sans", color="#1e293b")
    )
    return fig

def plot_confusion_matrix(cm: list, classes: list, title: str = "Confusion Matrix Evaluasi"):
    """Heatmap confusion matrix berbasis Plotly dengan color scale YlGnBu yang cerah."""
    cm_arr = np.array(cm)
    cm_norm = cm_arr.astype('float') / cm_arr.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)

    text_vals = []
    for r in range(len(classes)):
        row_text = []
        for c in range(len(classes)):
            raw_cnt = cm_arr[r, c]
            pct = cm_norm[r, c] * 100
            row_text.append(f"{raw_cnt}<br>({pct:.0f}%)" if raw_cnt > 0 else "")
        text_vals.append(row_text)

    fig = go.Figure(data=go.Heatmap(
        z=cm_norm,
        x=classes,
        y=classes,
        text=text_vals,
        texttemplate="%{text}",
        colorscale="Greens",
        showscale=True,
        colorbar=dict(title="Proporsi"),
        hovertemplate="<b>Aktual: %{y}</b><br>Prediksi: %{x}<br>Proporsi dari kelas aktual: %{z:.1%}<extra></extra>"
    ))

    fig.update_layout(
        title=f"<b>{title}</b>",
        xaxis=dict(title="Prediksi Model", tickangle=-45),
        yaxis=dict(title="Kelas Aktual Lapangan", autorange="reversed"),
        height=560,
        margin=dict(l=40, r=20, t=50, b=70),
        font=dict(family="Plus Jakarta Sans")
    )
    return fig

def plot_feature_importance_comparison(rf_feats: list, xgb_feats: list, top_n: int = 12):
    """Diagram komparasi fitur dengan warna Emerald untuk RF dan Navy Blue untuk XGBoost."""
    df_rf = pd.DataFrame(rf_feats[:top_n]).copy()
    df_xgb = pd.DataFrame(xgb_feats[:top_n]).copy()

    df_rf["Model"] = "Random Forest"
    df_xgb["Model"] = "XGBoost"

    df_rf["rel_importance"] = (df_rf["importance"] / df_rf["importance"].max()) * 100
    df_xgb["rel_importance"] = (df_xgb["importance"] / df_xgb["importance"].max()) * 100

    combined = pd.concat([df_rf, df_xgb])

    fig = px.bar(
        combined,
        x="rel_importance",
        y="feature",
        color="Model",
        barmode="group",
        orientation="h",
        labels={"rel_importance": "Relative Importance (%)", "feature": "Fitur"},
        color_discrete_map={"Random Forest": "#b9822f", "XGBoost": "#1f6b45"}
    )

    fig.update_layout(
        title=f"<b>Perbandingan Feature Importance Top {top_n}</b>",
        height=520,
        margin=dict(l=10, r=20, t=45, b=25),
        yaxis=dict(autorange="reversed"),
        plot_bgcolor='#ffffff',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(family="Plus Jakarta Sans")
    )
    return fig

def plot_what_if_shift(comparison_list: list):
    """Visualisasi pergeseran probabilitas: hijau untuk kenaikan, merah untuk penurunan."""
    df = pd.DataFrame(comparison_list).sort_values(by="scen_rank")

    colors = ['#16a34a' if d > 0 else '#dc2626' if d < 0 else '#94a3b8' for d in df["prob_delta"]]

    fig = go.Figure(go.Bar(
        x=df["prob_delta"],
        y=df["crop"],
        orientation='h',
        marker=dict(color=colors),
        text=df["prob_delta"].apply(lambda v: f"{v:+.1f}%" if abs(v) > 0.05 else "0.0%"),
        textposition='outside',
        textfont=dict(weight="bold", size=11),
        hovertemplate="<b>%{y}</b><br>Delta: %{x:+.2f}%<extra></extra>"
    ))

    max_val = max(abs(df["prob_delta"].min()), abs(df["prob_delta"].max()), 1.0)
    limit = max(max_val * 1.35, 3.0)

    fig.add_vline(x=0, line_dash="solid", line_color="#94a3b8", line_width=1.5)

    fig.update_layout(
        title="<b>Pergeseran Probabilitas (Skenario Baru vs Baseline)</b>",
        xaxis=dict(title="Delta Probabilitas (%)", range=[-limit, limit]),
        yaxis=dict(title="", autorange="reversed"),
        height=420,
        margin=dict(l=10, r=30, t=35, b=25),
        plot_bgcolor='#ffffff',
        font=dict(family="Plus Jakarta Sans")
    )
    return fig
