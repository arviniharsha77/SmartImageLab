@echo off
cd /d "%~dp0"
py -m pip install -r requirements.txt
if errorlevel 1 goto fail
py backend\server.py
pause
exit /b
:fail
echo Please install Python 3 and try again.
pause
