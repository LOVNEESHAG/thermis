@echo off
REM THERMIS Setup & Run Script for Windows
REM Double-click this file to install and run

echo ============================================
echo   THERMIS - Urban Heat Mitigation AI
echo   Bhartiya Antariksh Hackathon 2026
echo ============================================
echo.

REM Check Python
python --version 2>NUL
if %errorlevel% neq 0 (
    echo ERROR: Python not found. Please install Python 3.9+ from python.org
    pause
    exit /b 1
)

echo [1/3] Installing dependencies...
pip install -r requirements.txt

echo.
echo [2/3] Running pipeline (synthetic demo)...
python main.py --city Jaipur --pixels 3000

echo.
echo [3/3] Launching Streamlit dashboard...
echo Open your browser at: http://localhost:8501
streamlit run dashboard/app.py

pause
