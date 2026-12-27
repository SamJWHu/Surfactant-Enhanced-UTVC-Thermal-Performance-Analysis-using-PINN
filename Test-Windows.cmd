@echo off
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0" || goto :failed
if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>nul
    if errorlevel 1 goto :python_missing
    py -3.12 -m venv ".venv"
    if errorlevel 1 goto :python_missing
)
set "UTVC_PY=.venv\Scripts\python.exe"
"%UTVC_PY%" -m pip install -r requirements.txt
if errorlevel 1 goto :failed
rem Build before replay so nothing else can create runs first.
"%UTVC_PY%" -m utvc.parametric_web "runs\moments.json"
if errorlevel 1 goto :failed
"%UTVC_PY%" "wordpress\package.py" --moments "runs\moments.json" --out "runs\utvc-studio.zip"
if errorlevel 1 goto :failed
"%UTVC_PY%" -m utvc doctor
if errorlevel 1 goto :failed
"%UTVC_PY%" -m unittest discover -s tests -v
if errorlevel 1 goto :failed
"%UTVC_PY%" -m utvc evaluate --run examples\80W --out runs\windows-replay
if errorlevel 1 goto :failed
echo Finished. Plugin: runs\utvc-studio.zip
echo Open runs\windows-replay\T_C.png and runs\windows-replay\pinn_metrics.csv.
if /i not "%~1"=="--no-pause" pause
exit /b 0
:python_missing
echo Install 64-bit Python 3.12 and its py launcher from python.org, then rerun this file.
:failed
echo Test did not finish. Review the first error printed above.
if /i not "%~1"=="--no-pause" pause
exit /b 1
