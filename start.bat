@echo off
rem One-click launcher for CrowdSense. Keep this window open while you use the dashboard.
cd /d "%~dp0"
set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY if exist "..\queue-collapse-predictor\.venv\Scripts\python.exe" (
    rem Reuse the queue project's environment: it already has Flask, XGBoost, OpenCV and YOLOv8.
    set "PY=..\queue-collapse-predictor\.venv\Scripts\python.exe"
)
if not defined PY (
    echo Setting up for the first time - this needs internet once and can take several minutes...
    python -m venv .venv || goto :nopython
    .venv\Scripts\python.exe -m pip install -r requirements.txt || goto :failed
    set "PY=.venv\Scripts\python.exe"
)
echo Using Python: %PY%
"%PY%" -c "import flask, numpy, scipy, sklearn, joblib, xgboost, cv2" 2>nul || (
    echo Installing missing packages...
    "%PY%" -m pip install -r requirements.txt || goto :failed
)
start "" cmd /c "timeout /t 12 >nul & start http://127.0.0.1:5000"
echo.
echo CrowdSense is starting. The first start trains the forecaster and runs the study (about a minute).
echo The browser opens by itself; if it says "refused to connect", wait a few seconds and press Reload.
echo Close this window to stop CrowdSense.
echo.
"%PY%" run.py
pause
exit /b

:nopython
echo Python was not found. Install Python 3.10+ from python.org (tick "Add python.exe to PATH") and try again.
pause
exit /b

:failed
echo Installing packages failed. Check your internet connection and run start.bat again.
pause
