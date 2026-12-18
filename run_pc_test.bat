@echo off
rem Installs requirements, then runs tests, the demo and the speed check on this PC.
rem Results go to outputs\pc_test.txt. The virtual environment lives outside OneDrive.
cd /d "%~dp0"
set "VENV=%USERPROFILE%\ariadne-venv"
set "LOG=outputs\pc_test.txt"
set "PYTHONIOENCODING=utf-8"
if not exist outputs mkdir outputs

echo START %DATE% %TIME%> "%LOG%"
set "PY="
for %%V in (3.11 3.12 3.13 3.14 3.10) do (
  if not defined PY (
    py -%%V --version >nul 2>&1 && set "PY=py -%%V"
  )
)
if not defined PY (
  python --version >nul 2>&1 && set "PY=python"
)
echo === pythons on this PC>> "%LOG%"
py -0p>> "%LOG%" 2>&1
where python>> "%LOG%" 2>&1
if not defined PY (
  echo STOP no python found>> "%LOG%"
  goto :finish
)
echo USING %PY%>> "%LOG%"
%PY% --version>> "%LOG%" 2>&1
if not exist "%VENV%\Scripts\python.exe" %PY% -m venv "%VENV%">> "%LOG%" 2>&1

"%VENV%\Scripts\python.exe" -m pip install -q -r requirements.txt>> "%LOG%" 2>&1
if errorlevel 1 (
  echo STOP pip install failed>> "%LOG%"
  goto :finish
)

echo === pytest>> "%LOG%"
"%VENV%\Scripts\python.exe" -m pytest -q --no-header>> "%LOG%" 2>&1
echo PYTEST_EXIT %ERRORLEVEL% >> "%LOG%"

echo === demo>> "%LOG%"
"%VENV%\Scripts\python.exe" -m ariadne_nav.viz.demo --size 64 --seed 1 >> "%LOG%" 2>&1
echo DEMO_EXIT %ERRORLEVEL% >> "%LOG%"

echo === bench>> "%LOG%"
"%VENV%\Scripts\python.exe" -m ariadne_nav.eval.bench --size 256 >> "%LOG%" 2>&1
echo BENCH_EXIT %ERRORLEVEL% >> "%LOG%"

echo === step2>> "%LOG%"
"%VENV%\Scripts\python.exe" -m ariadne_nav.eval.step2 >> "%LOG%" 2>&1
echo STEP2_EXIT %ERRORLEVEL% >> "%LOG%"

echo === step3>> "%LOG%"
"%VENV%\Scripts\python.exe" -m ariadne_nav.eval.step3 >> "%LOG%" 2>&1
echo STEP3_EXIT %ERRORLEVEL% >> "%LOG%"

:finish
echo DONE %DATE% %TIME%>> "%LOG%"
