@echo off
title AgroDecide - SPK Rekomendasi Tanaman FATISDA UNS
echo =========================================================================
echo    AGRODECIDE: SISTEM PENDUKUNG KEPUTUSAN REKOMENDASI TANAMAN
echo    Program Studi Sains Data - FATISDA Universitas Sebelas Maret (2026)
echo =========================================================================
echo.
echo [1/2] Memeriksa dependensi dan file model...
cd /d "%~dp0"

if not exist "models\xgb_model.joblib" (
    echo Model belum ditemukan, menjalankan pipeline pelatihan otomatis...
    python src\train.py
)

echo [2/2] Menjalankan server aplikasi Streamlit...
echo.
streamlit run app.py --server.port 8501 --server.headless false

pause
