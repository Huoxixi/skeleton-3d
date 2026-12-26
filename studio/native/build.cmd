@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem SPDX-License-Identifier: GPL-3.0-only
rem Run in an x64 developer prompt or locate the x64 toolchain automatically.
if /i "%VSCMD_ARG_TGT_ARCH%"=="x64" goto build
set "FINDER=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%FINDER%" goto missing
for /f "usebackq delims=" %%I in (`"%FINDER%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%I"
if not defined VSROOT goto missing
call "%VSROOT%\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
:build
pushd "%~dp0.." || exit /b 1
if not exist build\ mkdir build
if not exist build\ goto failure
cl.exe /nologo /std:c++17 /O2 /MT /EHsc /LD native\surface.cpp /Fo:build\surface.obj /Fe:surface.dll /link /IMPLIB:build\surface.lib
if errorlevel 1 goto failure
popd
exit /b 0
:failure
popd
exit /b 1
:missing
echo Install Visual Studio Build Tools with Desktop development with C++ and a Windows SDK, or use an x64 Native Tools prompt. 1>&2
exit /b 1
