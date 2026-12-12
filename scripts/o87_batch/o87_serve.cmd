@echo off
rem ============================================================
rem O87 tela serve — production HTTP API launcher (CRLF, goto)
rem Registered as scheduled task O87TelaServe (ONLOGON).
rem Manual run:  schtasks /run /tn O87TelaServe
rem Stop:        taskkill /f /im tela.exe   (or by port 18765 owner)
rem ============================================================
setlocal
set "TELA_MODELS=D:\AI-Work\tela\models"
set "TELA_SPILL_DIR=D:\AI-Work\tela\spill"
set "TELA_LOG=D:\AI-Work\h3-speed-o87\serve_logs\serve.log"
set "TELA_BIN=D:\AI-Work\tela-wt-int\native\build\sm89\tela.exe"
if exist "%TELA_BIN%" goto :found
set "TELA_BIN=%~dp0..\..\native\build\sm89\tela.exe"
if exist "%TELA_BIN%" goto :found
set "TELA_BIN=%~dp0..\..\bin\tela.exe"
if exist "%TELA_BIN%" goto :found
echo [o87-serve] ERROR: tela.exe not found
exit /b 2
:found
if not exist "D:\AI-Work\h3-speed-o87\serve_logs" mkdir "D:\AI-Work\h3-speed-o87\serve_logs"
echo [o87-serve] %date% %time% starting serve port=18765 preset=anyflow2-ref2va.txt bin=%TELA_BIN% >> "%TELA_LOG%"
"%TELA_BIN%" serve --port 18765 --preset anyflow2-ref2va.txt >> "%TELA_LOG%" 2>&1
echo [o87-serve] %date% %time% serve exited rc=%ERRORLEVEL% >> "%TELA_LOG%"
endlocal
