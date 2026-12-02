@echo off
setlocal
cd /d "%~dp0"
if not exist build mkdir build
if not "%~1"=="" goto mingw
if not defined VCToolsInstallDir call "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
cd build
cl /nologo /O2 /EHsc /std:c++17 /LD ..\bound.cpp /Fe:bound.dll
exit /b %errorlevel%
:mingw
"%~1" -O3 -std=c++17 -static -shared -s bound.cpp -o build\bound.dll
exit /b %errorlevel%
