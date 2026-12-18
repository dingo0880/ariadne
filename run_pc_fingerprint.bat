@echo off
rem Writes building board fingerprints so they can be compared with other computers. Results go to outputs\board_fingerprint_building_win.json.
cd /d "%~dp0"
set "VENV=%USERPROFILE%\ariadne-venv"
set "LOG=outputs\pc_fingerprint.txt"
set "PYTHONIOENCODING=utf-8"
if not exist outputs mkdir outputs

echo START %DATE% %TIME%> "%LOG%"
"%VENV%\Scripts\python.exe" -m pytest -q --no-header tests\test_board_ties.py>> "%LOG%" 2>&1
echo TIE_TEST_EXIT %ERRORLEVEL% >> "%LOG%"
"%VENV%\Scripts\python.exe" scripts\board_fingerprint.py outputs\board_fingerprint_building_win.json cqb fire>> "%LOG%" 2>&1
echo FINGERPRINT_EXIT %ERRORLEVEL% >> "%LOG%"
echo DONE %DATE% %TIME%>> "%LOG%"
