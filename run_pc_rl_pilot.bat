@echo off
rem Short pilot training (pilot_steps in configs\rl\ppo_main.yaml) to measure speed. Results go to outputs\pc_rl_pilot.txt.
cd /d "%~dp0"
set "VENV=%USERPROFILE%\ariadne-venv"
set "LOG=outputs\pc_rl_pilot.txt"
set "PYTHONIOENCODING=utf-8"
if not exist outputs mkdir outputs

echo START %DATE% %TIME%> "%LOG%"
"%VENV%\Scripts\python.exe" -m ariadne_nav.rl.train --run-seed 0 --pilot --max-hours 2 >> "%LOG%" 2>&1
echo TRAIN_EXIT %ERRORLEVEL% >> "%LOG%"
echo DONE %DATE% %TIME%>> "%LOG%"
