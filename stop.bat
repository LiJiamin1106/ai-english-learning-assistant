@echo off

echo Shutting down AI English Tutor...
taskkill /IM server.exe /F 2>nul
taskkill /IM cpolar.exe /F 2>nul

echo.
echo Done. server and cpolar have been stopped.
pause
