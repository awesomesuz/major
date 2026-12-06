@echo off
rem Runs audio_to_text.py and restarts it automatically if it crashes.
rem It continues where it stopped: videos already in main.json are skipped.
rem To stop it, close this window (only the current video is lost).
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set HF_HUB_DISABLE_SYMLINKS_WARNING=1

set PY=
where python >nul 2>nul && set PY=python
if not defined PY (where py >nul 2>nul && set PY=py)
if not defined PY (
  echo Python was not found. Run setup.bat in the annotation_editor folder first.
  pause
  exit /b 1
)

echo Transcribing... progress is written to run_log.txt
echo Close this window to stop. Run this file again to continue later.
:loop
%PY% -u audio_to_text.py >> run_log.txt 2>> run_err.txt
if %errorlevel%==1 (
  echo [%date% %time%] crashed, restarting in 10 s >> run_log.txt
  timeout /t 10 /nobreak > nul
  goto loop
)
