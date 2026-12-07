@echo off
rem Double-click to start the hc2 GUI in your browser (http://localhost:8501).
rem Close this window to stop the program.
title hc2 - Hc2 analysis
set "ENV=%USERPROFILE%\anaconda3\envs\hc2"
if not exist "%ENV%\python.exe" (
    echo Python environment not found: %ENV%
    echo Create it with:  conda create -y -n hc2 python=3.12
    echo then:            "%ENV%\python.exe" -m pip install -r requirements.txt
    pause
    exit /b 1
)
set "PATH=%ENV%;%ENV%\Library\bin;%ENV%\Scripts;%PATH%"
cd /d "%~dp0"
"%ENV%\python.exe" -m hc2 gui %*
pause
