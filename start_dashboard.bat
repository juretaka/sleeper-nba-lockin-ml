@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\sleeper-lockin.exe" (
    echo [ERROR] Virtual environment not found at ".venv\Scripts\sleeper-lockin.exe".
    echo Run the Desktop Setup commands in README.md first:
    echo   python -m venv .venv
    echo   .venv\Scripts\pip install -r requirements-dev.txt
    echo   .venv\Scripts\pip install -e . --no-deps
    pause
    exit /b 1
)

echo Launching Sleeper NBA Lock-In Pro Dashboard on http://127.0.0.1:8050 ...
echo Keep this window open while using the dashboard. Press Ctrl+C to stop.
".venv\Scripts\sleeper-lockin.exe" serve --host 127.0.0.1 --port 8050
pause
