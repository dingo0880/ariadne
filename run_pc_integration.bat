@echo off
rem Integration tests: movement-rule cross-check, training path vs evaluation path (RL env tests).
rem No RL training. Results go to outputs\pc_integration.txt.
cd /d "%~dp0"
set "VENV=%USERPROFILE%\ariadne-venv"
set "LOG=outputs\pc_integration.txt"
set "PYTHONIOENCODING=utf-8"
if not exist outputs mkdir outputs

echo START %DATE% %TIME%> "%LOG%"
"%VENV%\Scripts\python.exe" -m pytest -q --no-header -p no:cacheprovider -rs tests\test_movement_rules.py tests\test_rl_env.py tests\test_rl_policy.py >> "%LOG%" 2>&1
echo PYTEST_EXIT %ERRORLEVEL% >> "%LOG%"
echo DONE %DATE% %TIME%>> "%LOG%"
