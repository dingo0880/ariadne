@echo off
rem Runs the tests and the Step 4 boards on this PC. Results go to outputs\pc_step4.txt.
cd /d "%~dp0"
set "VENV=%USERPROFILE%\ariadne-venv"
set "LOG=outputs\pc_step4.txt"
set "PYTHONIOENCODING=utf-8"
if not exist outputs mkdir outputs

echo START %DATE% %TIME%> "%LOG%"
"%VENV%\Scripts\python.exe" -c "import os; print('CPU', os.cpu_count())">> "%LOG%" 2>&1
"%VENV%\Scripts\python.exe" -m pip install -q -r requirements.txt>> "%LOG%" 2>&1
if errorlevel 1 (
  echo STOP pip install failed>> "%LOG%"
  goto :finish
)

echo === pytest>> "%LOG%"
"%VENV%\Scripts\python.exe" -m pytest -q --no-header>> "%LOG%" 2>&1
echo PYTEST_EXIT %ERRORLEVEL% >> "%LOG%"

echo === step4>> "%LOG%"
"%VENV%\Scripts\python.exe" -m ariadne_nav.eval.step4 --reuse >> "%LOG%" 2>&1
echo STEP4_EXIT %ERRORLEVEL% >> "%LOG%"

echo === step4 report>> "%LOG%"
"%VENV%\Scripts\python.exe" -m ariadne_nav.eval.step4 --reuse >> "%LOG%" 2>&1
echo STEP4B_EXIT %ERRORLEVEL% >> "%LOG%"

echo === step4 v2>> "%LOG%"
"%VENV%\Scripts\python.exe" -m ariadne_nav.eval.step4 --v2 >> "%LOG%" 2>&1
echo STEP4V2_EXIT %ERRORLEVEL% >> "%LOG%"

:finish
echo DONE %DATE% %TIME%>> "%LOG%"
