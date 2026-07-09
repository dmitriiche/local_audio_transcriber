# Whisper Transcriber — one-time setup script
# Run from the project folder:  .\setup.ps1

Set-Location $PSScriptRoot

# ── 1. Python virtual environment ─────────────────────────────────────────────
Write-Host ""
Write-Host "[1/3] Creating virtual environment..." -ForegroundColor Cyan
python -m venv .venv
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: python not found. Install Python 3.9+ from https://python.org" -ForegroundColor Red
    exit 1
}

Write-Host "[1/3] Installing Python dependencies..." -ForegroundColor Cyan
.\.venv\Scripts\pip install --upgrade pip --quiet
.\.venv\Scripts\pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Python dependency installation failed." -ForegroundColor Red
    exit 1
}

# ── 2. FFMPEG ─────────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "[2/3] Checking for FFMPEG..." -ForegroundColor Cyan

$ffmpegFound = $null -ne (Get-Command ffmpeg -ErrorAction SilentlyContinue)

if ($ffmpegFound) {
    $ffmpegVersion = (ffmpeg -version 2>&1 | Select-String "ffmpeg version").ToString().Trim()
    Write-Host "      FFMPEG already installed: $ffmpegVersion" -ForegroundColor Green
} else {
    Write-Host "      FFMPEG not found. Attempting install via winget..." -ForegroundColor Yellow

    $wingetFound = $null -ne (Get-Command winget -ErrorAction SilentlyContinue)

    if ($wingetFound) {
        winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
        if ($LASTEXITCODE -eq 0) {
            Write-Host "      FFMPEG installed successfully." -ForegroundColor Green
            Write-Host "      NOTE: Open a new terminal window before launching the app" -ForegroundColor Yellow
            Write-Host "            so that FFMPEG is available in PATH." -ForegroundColor Yellow
        } else {
            Write-Host "      winget install failed. Please install FFMPEG manually:" -ForegroundColor Red
            Write-Host "      https://www.gyan.dev/ffmpeg/builds/" -ForegroundColor White
            Write-Host "      Then add the bin/ folder to your system PATH." -ForegroundColor White
        }
    } else {
        Write-Host "      winget not available. Please install FFMPEG manually:" -ForegroundColor Yellow
        Write-Host "      https://www.gyan.dev/ffmpeg/builds/" -ForegroundColor White
        Write-Host "      Then add the bin/ folder to your system PATH." -ForegroundColor White
    }
}

# ── 3. Done ───────────────────────────────────────────────────────────────────
Write-Host ""
Write-Host "[3/3] Setup complete!" -ForegroundColor Green
Write-Host ""
Write-Host "Launch the app with:" -ForegroundColor White
Write-Host "  Double-click 'Launch Whisper Transcriber.bat'" -ForegroundColor Yellow
Write-Host "  or run: .\.venv\Scripts\python app.py" -ForegroundColor Yellow
Write-Host ""
