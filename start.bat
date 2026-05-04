@echo off
chcp 65001 >nul 2>&1
title Physics-Informed ANN Dashboard
cd /d "%~dp0"

echo ============================================
echo   Physics-Informed GAN-ANN Dashboard
echo ============================================
echo.

REM ---- Check Python ----
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found! Please install Python 3.9+ first.
    echo   Download: https://www.python.org/downloads/
    pause
    exit /b 1
)
echo [OK] Python: 
python --version 2>&1
echo.

REM ---- Check & Install Streamlit ----
python -c "import streamlit; print('streamlit', streamlit.__version__)" >nul 2>&1
if %errorlevel% neq 0 (
    echo [WARN] Streamlit not found, installing now...
    pip install -q streamlit>=1.28.0
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to install streamlit. Try manually:
        echo   pip install streamlit
        pause
        exit /b 1
    )
    echo [OK] Streamlit installed.
    echo.
) else (
    for /f "tokens=2 delims= " %%v in ('python -c "import streamlit; print(streamlit.__version__)"') do set _sv=%%v
    echo [OK] Streamlit v%_sv%
    echo.
)

REM ---- Check other key dependencies (optional, won't block start) ----
python -c "import torch" >nul 2>&1
if %errorlevel% neq 0 echo [WARN] PyTorch not found. Some model features may not work.
python -c "import matplotlib" >nul 2>&1
if %errorlevel% neq 0 echo [WARN] matplotlib not found. Charts will not display.

echo --------------------------------------------
echo   Starting server at http://localhost:8501
echo   Press Ctrl+C to stop the server
echo --------------------------------------------
echo.

streamlit run app.py --server.port 8501 --browser.gatherUsageStats false

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Streamlit failed to start!
    echo.
    echo Troubleshooting:
    echo   1. Reinstall: pip uninstall streamlit && pip install streamlit==1.38.0
    echo   2. Install all deps: pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

pause
