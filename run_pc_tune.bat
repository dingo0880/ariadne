@echo off
rem Checks board difficulty with the random agent and the oracle. Results go to outputs\pc_tune.txt.
cd /d "%~dp0"
set "VENV=%USERPROFILE%\ariadne-venv"
set "LOG=outputs\pc_tune.txt"
set "PYTHONIOENCODING=utf-8"
if not exist outputs mkdir outputs

echo START %DATE% %TIME%> "%LOG%"
"%VENV%\Scripts\python.exe" -c "import os; print('CPU', os.cpu_count())">> "%LOG%" 2>&1
"%VENV%\Scripts\python.exe" -m pip install -q -r requirements.txt>> "%LOG%" 2>&1

echo === retreat>> "%LOG%"
"%VENV%\Scripts\python.exe" -m ariadne_nav.eval.difficulty --scenario retreat >> "%LOG%" 2>&1
echo RETREAT_EXIT %ERRORLEVEL% >> "%LOG%"

echo === cbrn>> "%LOG%"
"%VENV%\Scripts\python.exe" -m ariadne_nav.eval.difficulty --scenario cbrn >> "%LOG%" 2>&1
echo CBRN_EXIT %ERRORLEVEL% >> "%LOG%"

echo DONE %DATE% %TIME%>> "%LOG%"
