@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>&1
if errorlevel 1 (
  python -X utf8 website.py
) else (
  py -3.12 -X utf8 website.py
)
if errorlevel 1 (
  echo Check that 64-bit Python 3.12 is installed and read the message above.
  pause
  exit /b 1
)
