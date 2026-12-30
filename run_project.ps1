# OceanEmbed Project Launcher (PowerShell)
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "🌊 OceanEmbed: Oceanographic Foundation Model & Embeddings" -ForegroundColor Cyan
Write-Host "   SIH 2026 | Problem Statement 26066" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host ""

# 1. Activate venv if present
if (Test-Path "$ScriptDir\.venv\Scripts\Activate.ps1") {
    Write-Host "[1/3] Activating virtual environment (.venv)..." -ForegroundColor Yellow
    & "$ScriptDir\.venv\Scripts\Activate.ps1"
} elseif (Test-Path "$ScriptDir\venv\Scripts\Activate.ps1") {
    Write-Host "[1/3] Activating virtual environment (venv)..." -ForegroundColor Yellow
    & "$ScriptDir\venv\Scripts\Activate.ps1"
} else {
    Write-Host "[1/3] Checking Python installation..." -ForegroundColor Yellow
}

# 2. Check Python
try {
    $pythonVersion = & python --version 2>&1
    Write-Host "      Detected $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "[ERROR] Python was not found on your system or in PATH!" -ForegroundColor Red
    Write-Host "Please install Python 3.10+ and ensure it is added to PATH."
    Read-Host "Press Enter to exit"
    exit 1
}

# 3. Check dependencies
Write-Host "[2/3] Checking dependencies..." -ForegroundColor Yellow
python -c "import fastapi, uvicorn, torch" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "      Installing required dependencies..." -ForegroundColor Yellow
    if (Test-Path "$ScriptDir\requirements.txt") {
        pip install -r requirements.txt
    }
    pip install fastapi uvicorn
} else {
    Write-Host "      All core dependencies verified." -ForegroundColor Green
}

# 4. Launch Prototype
Write-Host "[3/3] Launching OceanEmbed Working Prototype..." -ForegroundColor Cyan
Write-Host "Server running on http://127.0.0.1:8000 and opening browser..." -ForegroundColor Green
Write-Host "(Press Ctrl+C to stop the server)`n" -ForegroundColor DarkGray

if ($args[0] -eq "--streamlit" -or $args[0] -eq "streamlit") {
    streamlit run dashboard/app.py
} else {
    python run_dashboard.py
}
