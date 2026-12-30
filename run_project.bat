@echo off
setlocal enabledelayedexpansion

:: Switch console to UTF-8 to prevent unicode encoding errors with emojis
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

:: Always navigate to the project directory
cd /d "%~dp0"

echo ======================================================================
echo    OceanEmbed: Oceanographic Foundation Model ^& Embeddings
echo    SIH 2026 ^| Problem Statement 26066
echo ======================================================================
echo.

:: Step 1: Detect and activate virtual environment if available
if exist ".venv\Scripts\activate.bat" (
    echo [1/3] Activating virtual environment [.venv]...
    call ".venv\Scripts\activate.bat"
) else if exist "venv\Scripts\activate.bat" (
    echo [1/3] Activating virtual environment [venv]...
    call "venv\Scripts\activate.bat"
) else (
    echo [1/3] Checking Python installation...
)

:: Step 2: Verify Python is available
where python >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Python was not found on your system or in PATH!
    echo Please install Python 3.10+ and make sure to check "Add Python to PATH".
    echo.
    pause
    exit /b 1
)

python --version

:: Step 3: Check required packages
echo [2/3] Checking dependencies...
python -c "import fastapi, uvicorn, torch" >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo       Required packages missing. Installing dependencies...
    if exist "requirements.txt" (
        pip install -r requirements.txt
    )
    pip install fastapi uvicorn
    if %ERRORLEVEL% neq 0 (
        echo [WARNING] Could not install some dependencies. Proceeding anyway...
    )
) else (
    echo       All core dependencies verified.
)

:: Step 4: Run Prototype Launcher or specified target
echo [3/3] Launching OceanEmbed Working Prototype...
echo.
echo Server will start on http://127.0.0.1:8000 and automatically open your web browser.
echo (Press CTRL+C anytime in this window to stop the server)
echo.

if /i "%~1"=="--streamlit" (
    streamlit run dashboard/app.py
) else if /i "%~1"=="streamlit" (
    streamlit run dashboard/app.py
) else (
    python run_dashboard.py
)

if %ERRORLEVEL% neq 0 (
    echo.
    echo [NOTICE] Process ended with exit code %ERRORLEVEL%.
)

echo.
echo Press any key to exit...
pause >nul
