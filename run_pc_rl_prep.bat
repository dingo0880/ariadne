@echo off
rem Before RL training: full test suite (no torch yet), then a hardware check (CPU, memory, disk, GPU). Installs nothing.
rem Results go to outputs\pc_rl_prep.txt.
cd /d "%~dp0"
set "VENV=%USERPROFILE%\ariadne-venv"
set "LOG=outputs\pc_rl_prep.txt"
set "PYTHONIOENCODING=utf-8"
if not exist outputs mkdir outputs
echo START %DATE% %TIME%> "%LOG%"
echo === pytest>> "%LOG%"
"%VENV%\Scripts\python.exe" -m pytest -q --no-header -p no:cacheprovider -rs tests >> "%LOG%" 2>&1
echo PYTEST_EXIT %ERRORLEVEL% >> "%LOG%"
echo === pc check>> "%LOG%"
"%VENV%\Scripts\python.exe" scripts\pc_check.py >> "%LOG%" 2>&1
echo CHECK_EXIT %ERRORLEVEL% >> "%LOG%"
echo DONE %DATE% %TIME%>> "%LOG%"
