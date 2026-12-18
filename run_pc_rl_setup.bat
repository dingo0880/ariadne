@echo off
rem Installs torch, stable-baselines3 and sb3-contrib into the project venv, then runs the RL tests.
rem TORCH_INDEX is filled in after run_pc_rl_check.bat shows the GPU driver. Results go to outputs\pc_rl_setup.txt.
cd /d "%~dp0"
set "VENV=%USERPROFILE%\ariadne-venv"
set "LOG=outputs\pc_rl_setup.txt"
set "PYTHONIOENCODING=utf-8"
rem Example: https://download.pytorch.org/whl/cu126  (left empty on purpose until the check is read)
set "TORCH_INDEX="
if not exist outputs mkdir outputs

echo START %DATE% %TIME%> "%LOG%"
if not defined TORCH_INDEX (
  echo STOP TORCH_INDEX is empty. Read outputs\pc_rl_check.txt first.>> "%LOG%"
  goto :finish
)
"%VENV%\Scripts\python.exe" -m pip install torch --index-url %TORCH_INDEX% >> "%LOG%" 2>&1
if errorlevel 1 (
  echo STOP torch install failed>> "%LOG%"
  goto :finish
)
"%VENV%\Scripts\python.exe" -m pip install -r requirements-rl.txt >> "%LOG%" 2>&1
if errorlevel 1 (
  echo STOP pip install failed>> "%LOG%"
  goto :finish
)
"%VENV%\Scripts\python.exe" scripts\pc_check.py >> "%LOG%" 2>&1
echo === pytest rl>> "%LOG%"
"%VENV%\Scripts\python.exe" -m pytest -q --no-header tests\test_rl_env.py tests\test_rl_policy.py >> "%LOG%" 2>&1
echo PYTEST_EXIT %ERRORLEVEL% >> "%LOG%"

:finish
echo DONE %DATE% %TIME%>> "%LOG%"
