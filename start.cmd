@echo off
if exist "%~dp0.venv\Scripts\pythonw.exe" (
    start "" "%~dp0.venv\Scripts\pythonw.exe" -B "%~dp0app.py"
    exit /b
)
start "" pyw.exe -3 -B "%~dp0app.py"
