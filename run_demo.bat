@echo off
rem FieldEye demo launcher for Windows: double-click this file.
rem The first run creates a private Python environment in .venv and installs what the demo needs.
setlocal
cd /d "%~dp0"
title FieldEye demo

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY (
  echo Python was not found. Install Python 3.10 to 3.12 from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" in the installer, then double-click this file again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo First run: installing the demo. This takes a few minutes and needs an internet connection.
  %PY% -m venv .venv || (echo Could not create the Python environment. & pause & exit /b 1)
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  ".venv\Scripts\python.exe" -m pip install torch numpy pillow fastapi uvicorn python-multipart gradio || (echo Installation failed. Check the internet connection and try again. & rmdir /s /q .venv & pause & exit /b 1)
)

set "CKPT="
if exist "outputs\hybrid_best.pt" set "CKPT=outputs/hybrid_best.pt"
if not defined CKPT for %%f in (outputs\*_best.pt) do if not defined CKPT set "CKPT=outputs/%%~nxf"
if not defined CKPT (
  echo No trained model found. Put hybrid_best.pt in the outputs folder and double-click this file again.
  pause
  exit /b 1
)
if /i not "%CKPT%"=="outputs/hybrid_best.pt" echo NOTE: outputs\hybrid_best.pt is missing, so the demo uses %CKPT% as a stand-in.

echo Starting FieldEye with %CKPT% ...
echo The page opens in the browser when the demo is ready: http://127.0.0.1:7860
echo Keep this window open while you use the demo. Close it to stop.
start "" /b powershell -NoProfile -Command "for($i=0;$i -lt 90;$i++){try{Invoke-WebRequest -UseBasicParsing http://127.0.0.1:7860/api/info | Out-Null; Start-Process 'http://127.0.0.1:7860'; break}catch{Start-Sleep -Seconds 1}}"
".venv\Scripts\python.exe" app.py
pause
