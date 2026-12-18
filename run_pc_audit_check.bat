@echo off
rem Checks the fixes for the pre-RL audit (R01-R08): full test suite, then the risk-filter check rerun.
rem Also saves CQB board fingerprints for the 2-stair boards. No RL training.
rem Results go to outputs\pc_audit_check.txt, outputs\filter_recheck.md, outputs\board_fingerprint_cqb2_win.json.
cd /d "%~dp0"
set "VENV=%USERPROFILE%\ariadne-venv"
set "LOG=outputs\pc_audit_check.txt"
set "PYTHONIOENCODING=utf-8"
if not exist outputs mkdir outputs

echo START %DATE% %TIME%> "%LOG%"
echo === pytest>> "%LOG%"
"%VENV%\Scripts\python.exe" -m pytest -q --no-header -p no:cacheprovider tests >> "%LOG%" 2>&1
echo PYTEST_EXIT %ERRORLEVEL% >> "%LOG%"
echo === cqb fingerprint (2 stairs, no saved one yet)>> "%LOG%"
"%VENV%\Scripts\python.exe" scripts\board_fingerprint.py outputs\board_fingerprint_cqb2_win.json cqb >> "%LOG%" 2>&1
echo FP_EXIT %ERRORLEVEL% >> "%LOG%"
echo === filter recheck>> "%LOG%"
"%VENV%\Scripts\python.exe" scripts\filter_recheck.py >> "%LOG%" 2>&1
echo FILTER_EXIT %ERRORLEVEL% >> "%LOG%"
echo DONE %DATE% %TIME%>> "%LOG%"
