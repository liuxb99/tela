@echo off
setlocal EnableExtensions
rem DirectWork -> tela render runner.
rem Task inbox:  D:\AI-Work\o87-dw\inbox\<request_id>.json   (o87_batch shots schema)
rem Output:      D:\AI-Work\o87-dw\out\<request_id>\
rem Result:      RESULT.txt (SUCCEEDED/FAILED + mp4 list)
set "RID=%DIRECTWORK_SECRET_REQUEST_ID%"
if "%RID%"=="" set "RID=%~1"
if "%RID%"=="" (
  echo [dw] ERROR: no request id ^(env DIRECTWORK_SECRET_REQUEST_ID or arg1^)
  exit /b 2
)
set "INBOX=D:\AI-Work\o87-dw\inbox"
set "OUTROOT=D:\AI-Work\o87-dw\out"
set "TASK=%INBOX%\%RID%.json"
set "OUT=%OUTROOT%\%RID%"
if not exist "%TASK%" (
  echo [dw] ERROR: task file missing: %TASK%
  exit /b 2
)
if not exist "%OUT%" mkdir "%OUT%"
set "TELA_MODELS=D:\AI-Work\tela\models"
rem DirectWork service env lacks ffmpeg; prepend known-good ffmpeg dirs
set "PATH=C:\Users\cyliu99\AppData\Local\hermes\tools\ffmpeg-9.0.1-win32-x64\bin;C:\Users\cyliu99\AppData\Local\Microsoft\WinGet\Links;%PATH%"
set "TELA_SPILL_DIR=D:\AI-Work\tela\spill"
rem kill-switch convention: DirectWork cancel creates kill\<RID>.kill to
rem interrupt the batch gracefully (batch consumes it and exits rc=1)
if not exist "D:\AI-Work\o87-dw\kill" mkdir "D:\AI-Work\o87-dw\kill"
set "O87_KILL_SWITCH=D:\AI-Work\o87-dw\kill\%RID%.kill"
rem stale kill file from a previous attempt must not abort this attempt:
rem a Job-Object cancel kills the tree without consuming the kill file
if exist "%O87_KILL_SWITCH%" del "%O87_KILL_SWITCH%"
set "PY=C:\Python314\python.exe"
if not exist "%PY%" set "PY=python"
echo [dw] rid=%RID% task=%TASK% out=%OUT%
rem fail-fast: ffmpeg binary must exist before burning a render cycle
rem (pure cmd builtins only — service env may lack PATH tools like where/find)
if not exist "C:\Users\cyliu99\AppData\Local\hermes\tools\ffmpeg-9.0.1-win32-x64\bin\ffmpeg.exe" (
  echo [dw] ERROR: ffmpeg.exe not found at known-good path
  echo ffmpeg-missing rid=%RID% > "%OUT%\RESULT.txt"
  exit /b 3
)
echo [dw] ffmpeg binary OK
echo [dw] start %DATE% %TIME%
"%PY%" "D:\AI-Work\tela-wt-int\scripts\o87_batch\o87_batch.py" --shots "%TASK%" --out-dir "%OUT%" > "%OUT%\batch_stdout.log" 2>&1
set "RC=%ERRORLEVEL%"
echo [dw] o87_batch exit=%RC% end %DATE% %TIME%
if not "%RC%"=="0" (
  echo FAILED rc=%RC% rid=%RID% > "%OUT%\RESULT.txt"
  exit /b %RC%
)
echo SUCCEEDED rc=0 rid=%RID% > "%OUT%\RESULT.txt"
for %%f in ("%OUT%\*.mp4") do echo mp4=%%~nf %%~zf bytes >> "%OUT%\RESULT.txt"
if exist "%OUT%\REPORT.md" copy /y "%OUT%\REPORT.md" "%OUT%\RESULT_report.md" >nul
exit /b 0
