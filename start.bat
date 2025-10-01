@echo off
color 0A
title Anomaly Detection System Launcher

echo ========================================
echo   NETWORK ANOMALY DETECTION SYSTEM
echo ========================================
echo.

echo [1/2] Starting Backend Server...
cd backend
start "Anomaly Detection Backend" cmd /k "python app.py"
cd ..

echo [2/2] Waiting for server to start...
timeout /t 4 /nobreak > nul

echo [3/3] Opening Frontend...
start "" "frontend\index.html"

echo.
echo ========================================
echo   SYSTEM READY!
echo ========================================
echo.
echo Backend:  http://localhost:5000
echo Frontend: Opened in browser
echo.
echo To stop: Close this window and the backend terminal
echo.
pause