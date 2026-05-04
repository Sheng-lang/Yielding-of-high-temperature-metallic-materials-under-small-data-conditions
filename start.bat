@echo off
chcp 65001 >nul 2>&1
title Physics-Informed ANN Dashboard
cd /d "%~dp0"
echo ============================================
echo   Physics-Informed GAN-ANN Dashboard
echo   Starting Streamlit server...
echo ============================================
echo.
streamlit run app.py --server.port 8501 --browser.gatherUsageStats false
pause
