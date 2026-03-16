# Quick Start Script - Launches both API and Streamlit UI
# Usage: .\start.ps1

Write-Host "============================================" -ForegroundColor Cyan
Write-Host "   RAG Document Assistant - Quick Start    " -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

# Check if virtual environment is activated
if (-not $env:VIRTUAL_ENV) {
    Write-Host "Activating virtual environment..." -ForegroundColor Yellow
    & ".\venv\Scripts\Activate.ps1"
}

Write-Host "Starting API Server..." -ForegroundColor Green
Write-Host "API will be available at: http://localhost:8000" -ForegroundColor White
Write-Host ""

# Start API in background
Start-Process powershell -ArgumentList "-NoExit", "-Command", "& '.\venv\Scripts\Activate.ps1'; python -m api.main"

# Wait a bit for API to start
Write-Host "Waiting for API to initialize..." -ForegroundColor Yellow
Start-Sleep -Seconds 3

Write-Host ""
Write-Host "Starting Streamlit Interface..." -ForegroundColor Green
Write-Host "UI will open in your browser at: http://localhost:8501" -ForegroundColor White
Write-Host ""
Write-Host "Press Ctrl+C to stop both servers" -ForegroundColor Yellow
Write-Host ""

# Start Streamlit (this will block)
streamlit run app.py
