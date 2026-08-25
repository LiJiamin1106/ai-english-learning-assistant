@echo off
cd /d "%~dp0"

echo ============================================
echo   AI English Tutor - Start
echo ============================================
echo.

rem CUDA runtime DLLs (cudart / cudnn) for server.exe
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin;%PATH%"

echo [1/3] Starting local server (model loading takes ~15s)...
if exist server.log del server.log
start "AI-English-Server" cmd /k "target\debug\server.exe > server.log 2>&1"

:wait_server
curl -s --connect-timeout 3 --max-time 3 http://localhost:3000/health 2>nul | findstr /c:"ok" >nul 2>&1
if errorlevel 1 (
    timeout /t 2 /nobreak >nul
    goto wait_server
)
echo       Server ready: http://localhost:3000

echo [2/3] Starting cpolar tunnel...
if exist cpolar.log del cpolar.log
start "Cpolar-Tunnel" cmd /k "cpolar.exe http 3000 -region=cn -log=stdout -log-level=info > cpolar.log 2>&1"

:wait_tunnel
timeout /t 2 /nobreak >nul
if not exist cpolar.log goto wait_tunnel
findstr /c:"Tunnel established at https://" cpolar.log >nul 2>&1
if errorlevel 1 goto wait_tunnel

echo [3/3] Done!
echo.
echo Local : http://localhost:3000
for /f "delims=" %%a in ('powershell -NoProfile -ExecutionPolicy Bypass -File cpolar_url.ps1') do set "PUBLIC_URL=%%a"
echo Public: %PUBLIC_URL%
echo.
echo Run stop.bat to shut down.
start "" http://localhost:3000
pause
