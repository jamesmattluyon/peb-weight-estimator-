@echo off
echo === GIC Steel Weight Estimator ===
echo.

:: Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed.
    echo Please install Python from https://www.python.org/downloads/
    pause
    exit /b
)

:: Install dependencies if not yet installed
echo Installing dependencies...
pip install -r requirements.txt --quiet

echo.
echo Starting app... Your browser will open automatically.
echo Press Ctrl+C to stop the app.
echo.

streamlit run app.py
pause
