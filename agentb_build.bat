@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 (echo VCVARS_FAIL & exit /b 1)
rmdir /s /q D:\AI-Work\tela-wt-b\native\build\sm89 2>nul
cd /d D:\AI-Work\tela-wt-b\native
cmake -S . -B build\sm89 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl -DCMAKE_CUDA_ARCHITECTURES=89 -DTELA_TESTS=OFF
if errorlevel 1 (echo CONFIGURE_FAIL & exit /b 1)
cmake --build build\sm89 -j 8
if errorlevel 1 (echo BUILD_FAIL & exit /b 1)
echo BUILD_OK