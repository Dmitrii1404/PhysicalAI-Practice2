@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Missing .venv. See LOCAL.md
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -u run_cpu.py
if errorlevel 1 (
  echo Training failed. See cpu-results\logs and the message above.
  pause
  exit /b 1
)
echo Results: cpu-results\results.csv
pause
