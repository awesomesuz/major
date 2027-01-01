@echo off
rem One-time setup: installs the Python packages this project needs.
rem Double-click this file after installing Python 3.12.x from python.org.
cd /d "%~dp0"

set PY=
where python >nul 2>nul && set PY=python
if not defined PY (where py >nul 2>nul && set PY=py)
if not defined PY (
  echo Python was not found.
  echo Install Python 3.12.x, for example 3.12.10, from
  echo https://www.python.org/downloads/release/python-31210/
  echo and tick "Add python.exe to PATH" during installation, then run this again.
  pause
  exit /b 1
)

%PY% -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else 1)"
if errorlevel 1 (
  echo Python 3.12.x is needed, for example 3.12.10. Newer versions do not work. You have:
  %PY% --version
  pause
  exit /b 1
)

echo Installing packages with:
%PY% --version
%PY% -m pip install --upgrade pip
%PY% -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo Installation failed. See the messages above.
  pause
  exit /b 1
)

echo.
echo Setup finished. To review: double-click "Review App.pyw".
pause
