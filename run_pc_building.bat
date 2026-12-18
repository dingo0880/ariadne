@echo off
rem Evaluates the CQB and building fire boards with every method, then writes reports and GIFs. Results go to outputs\pc_building.txt.
cd /d "%~dp0"
set "VENV=%USERPROFILE%\ariadne-venv"
set "LOG=outputs\pc_building.txt"
set "PYTHONIOENCODING=utf-8"
if not exist outputs mkdir outputs

echo START %DATE% %TIME%> "%LOG%"
"%VENV%\Scripts\python.exe" -c "import os; print('CPU', os.cpu_count())">> "%LOG%" 2>&1
echo === cqb>> "%LOG%"
"%VENV%\Scripts\python.exe" -m ariadne_nav.eval.step4 --with-v2 --scenario cqb >> "%LOG%" 2>&1
echo CQB_EXIT %ERRORLEVEL% >> "%LOG%"
copy /y outputs\step4\summary.md outputs\step4\summary_cqb.md >nul
echo CQB_DONE %DATE% %TIME%>> "%LOG%"
echo === fire>> "%LOG%"
"%VENV%\Scripts\python.exe" -m ariadne_nav.eval.step4 --with-v2 --scenario fire >> "%LOG%" 2>&1
echo FIRE_EXIT %ERRORLEVEL% >> "%LOG%"
copy /y outputs\step4\summary.md outputs\step4\summary_fire.md >nul
echo DONE %DATE% %TIME%>> "%LOG%"
