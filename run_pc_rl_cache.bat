@echo off
rem Records the spawn verdicts of the training and validation boards, then checks that replayed boards equal real ones.
rem Results go to outputs\pc_rl_cache.txt. The cache lives in outputs\rl\board_cache.
cd /d "%~dp0"
set "VENV=%USERPROFILE%\ariadne-venv"
set "LOG=outputs\pc_rl_cache.txt"
set "PYTHONIOENCODING=utf-8"
if not exist outputs mkdir outputs

echo START %DATE% %TIME%> "%LOG%"
echo === train>> "%LOG%"
"%VENV%\Scripts\python.exe" -m ariadne_nav.rl.board_cache build --role train >> "%LOG%" 2>&1
echo TRAIN_EXIT %ERRORLEVEL% >> "%LOG%"
echo === validation>> "%LOG%"
"%VENV%\Scripts\python.exe" -m ariadne_nav.rl.board_cache build --role validation >> "%LOG%" 2>&1
echo VAL_EXIT %ERRORLEVEL% >> "%LOG%"
echo === verify>> "%LOG%"
"%VENV%\Scripts\python.exe" -m ariadne_nav.rl.board_cache verify --role train --count 20 >> "%LOG%" 2>&1
echo VERIFY_EXIT %ERRORLEVEL% >> "%LOG%"
echo DONE %DATE% %TIME%>> "%LOG%"
