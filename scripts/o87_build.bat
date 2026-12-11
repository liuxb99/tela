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
rem Pin the MSVC compiler explicitly (a stale cache from a non-vcvars run
rem would otherwise pin msys64 g++ and break the configure).
set "CL_EXE="
for /f "delims=" %%i in ('where cl.exe 2^>nul') do if not defined CL_EXE set "CL_EXE=%%i"
if not defined CL_EXE (
  echo [build] cl.exe not found after vcvars64
  exit /b 1
)
rem Drop stale configure dir so the pinned compiler is re-detected cleanly.
if exist "D:\AI-Work\tela-wt-e\native\build\sm89" rmdir /s /q "D:\AI-Work\tela-wt-e\native\build\sm89"
cd /d D:\AI-Work\tela-wt-e\native
cmake --preset sm89 -DTELA_TESTS=OFF -DCMAKE_CXX_COMPILER="%CL_EXE%" -DCMAKE_CUDA_HOST_COMPILER="%CL_EXE%"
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