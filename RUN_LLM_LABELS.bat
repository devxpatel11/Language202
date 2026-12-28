@echo off
rem Double-click to label the 6,400 test items with a hosted model or with Ollama. The key you type is never shown or saved.
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (python src\run_api.py) else (py -3 src\run_api.py)
echo.
pause
