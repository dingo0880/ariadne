@echo off
rem Checks this PC for RL training: CPU, memory, disk, GPU and installed packages. Installs nothing.
rem Results go to outputs\pc_rl_check.txt.
cd /d "%~dp0"
set "VENV=%USERPROFILE%\ariadne-venv"
set "LOG=outputs\pc_rl_check.txt"
set "PYTHONIOENCODING=utf-8"
if not exist outputs mkdir outputs

echo START %DATE% %TIME%> "%LOG%"
"%VENV%\Scripts\python.exe" scripts\pc_check.py >> "%LOG%" 2>&1
echo CHECK_EXIT %ERRORLEVEL% >> "%LOG%"
echo DONE %DATE% %TIME%>> "%LOG%"
