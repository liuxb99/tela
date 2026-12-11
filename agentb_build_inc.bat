@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 (echo VCVARS_FAIL & exit /b 1)
cd /d D:\AI-Work\tela-wt-b\native
cmake --build build\sm89 -j 8
if errorlevel 1 (echo BUILD_FAIL & exit /b 1)
echo BUILD_OK