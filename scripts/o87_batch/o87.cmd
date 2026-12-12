@echo off
rem ============================================================
rem O87 tela AnyFlow2 production wrapper
rem Sets production env defaults, forwards all args to tela.exe
rem Works from repo (scripts/o87_batch/) and release package
rem via fallback path detection. CRLF + goto flow (cmd-safe).
rem Usage:  o87.cmd doctor
rem         o87.cmd render --preset anyflow2-ref2va ...
rem         o87.cmd serve --port 18765
rem ============================================================
setlocal
if "%TELA_MODELS%"=="" set "TELA_MODELS=D:\AI-Work\tela\models"
if "%TELA_SPILL_DIR%"=="" set "TELA_SPILL_DIR=D:\AI-Work\tela\spill"
set "TELA_BIN=%~dp0..\..\native\build\sm89\tela.exe"
if exist "%TELA_BIN%" goto :run
set "TELA_BIN=%~dp0..\..\bin\tela.exe"
if exist "%TELA_BIN%" goto :run
echo [o87] ERROR: tela.exe not found (repo and package layouts checked)
exit /b 2
:run
echo [o87] engine: %TELA_BIN%
echo [o87] models: %TELA_MODELS%
"%TELA_BIN%" %*
set "RC=%ERRORLEVEL%"
echo [o87] exit=%RC%
endlocal & exit /b %RC%
