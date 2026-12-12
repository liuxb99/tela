@echo off
rem ============================================================
rem O87 rollback — restore production tela.exe from good/ copy
rem Usage: o87_rollback.cmd [target_tela.exe_path]
rem Default target: repo build (native/build/sm89/tela.exe)
rem ============================================================
setlocal
set "GOOD=D:\AI-Work\o87-release\good"
set "TARGET=%~1"
if not defined TARGET set "TARGET=%~dp0..\..\native\build\sm89\tela.exe"
if not exist "%TARGET%" (
  echo [o87-rollback] ERROR target not found: %TARGET%
  exit /b 2
)
echo [o87-rollback] restoring %GOOD%\tela.exe -^> %TARGET%
copy /Y "%GOOD%\tela.exe" "%TARGET%" >nul
if errorlevel 1 (
  echo [o87-rollback] copy failed
  exit /b 3
)
set "GOTH=" & set "WANT="
for /f "skip=1 tokens=1" %%H in ('certutil -hashfile "%TARGET%" SHA256') do if not defined GOTH set "GOTH=%%H"
for /f "skip=1 tokens=1" %%H in ('certutil -hashfile "%GOOD%\tela.exe" SHA256') do if not defined WANT set "WANT=%%H"
if /I "%GOTH%"=="%WANT%" (
  echo [o87-rollback] OK sha256=%GOTH%
  exit /b 0
)
echo [o87-rollback] HASH MISMATCH got=%GOTH% want=%WANT%
exit /b 4
endlocal
