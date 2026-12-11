@echo off
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
where cl || (echo NO CL & exit /b 1)
cd /d D:\AI-Work\tela-wt-c\native
rmdir /s /q build-o87c 2>nul
cmake -S . -B build-o87c -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DTELA_TESTS=OFF -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl
if errorlevel 1 exit /b 1
cmake --build build-o87c --target tela --parallel 8