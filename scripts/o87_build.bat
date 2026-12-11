@echo off
rem ============================================================================
rem O87 engine build helper (Agent E deliverable)
rem   VS18 x64 (vcvars64) + CUDA 13.3 + Ninja, sm89 preset, engine-only target.
rem   Usage:  cmd /c D:\AI-Work\tela-wt-e\scripts\o87_build.bat
rem   Output: D:\AI-Work\tela-wt-e\native\build\sm89\tela.exe (or apps subdir)
rem ============================================================================
setlocal
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 (
  echo [build] vcvars64 FAILED
  exit /b 1
)
cd /d D:\AI-Work\tela-wt-e\native
cmake --preset sm89 -DTELA_TESTS=OFF
if errorlevel 1 (
  echo [build] configure FAILED
  exit /b 1
)
cmake --build build/sm89 --target tela-cli --parallel 20
if errorlevel 1 (
  echo [build] compile FAILED
  exit /b 1
)
echo [build] DONE
endlocal