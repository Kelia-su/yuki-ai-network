@echo off
chcp 65001 >nul
setlocal
set "PYTHONPATH=%~dp0src;%PYTHONPATH%"
if not defined YUKI_PYTHON set "YUKI_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%YUKI_PYTHON%" set "YUKI_PYTHON=python"
if "%~1"=="" (
  "%YUKI_PYTHON%" -m yuki.miner --help
) else (
  "%YUKI_PYTHON%" -u -m yuki.miner %*
)
exit /b %errorlevel%
