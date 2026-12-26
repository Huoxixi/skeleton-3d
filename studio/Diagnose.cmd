@echo off
setlocal
pushd "%~dp0.."
if errorlevel 1 exit /b 1
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -B -X utf8 studio\studio.py --check
) else (
    python -B -X utf8 studio\studio.py --check
)
set "status=%errorlevel%"
popd
if not "%status%"=="0" echo See studio/RUN.md for setup.
exit /b %status%
