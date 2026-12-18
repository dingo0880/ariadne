@echo off
rem Builds the city reports (tables, checks, GIFs) from saved results. Results go to outputs\pc_city.txt.
cd /d "%~dp0"
set "VENV=%USERPROFILE%\ariadne-venv"
set "LOG=outputs\pc_city.txt"
set "PYTHONIOENCODING=utf-8"
if not exist outputs mkdir outputs

echo START %DATE% %TIME%> "%LOG%"
echo === urban>> "%LOG%"
"%VENV%\Scripts\python.exe" -m ariadne_nav.eval.step4 --reuse --scenario urban >> "%LOG%" 2>&1
echo URBAN_EXIT %ERRORLEVEL% >> "%LOG%"
copy /y outputs\step4\summary.md outputs\step4\summary_urban.md >nul
echo === radiation>> "%LOG%"
"%VENV%\Scripts\python.exe" -m ariadne_nav.eval.step4 --reuse --scenario radiation >> "%LOG%" 2>&1
echo RADIATION_EXIT %ERRORLEVEL% >> "%LOG%"
copy /y outputs\step4\summary.md outputs\step4\summary_radiation.md >nul
echo DONE %DATE% %TIME%>> "%LOG%"
