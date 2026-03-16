# Run API Server
# Usage: .\run_api.ps1

Write-Host "Starting RAG API Server..." -ForegroundColor Green
Write-Host ""

# Activate virtual environment
& ".\venv\Scripts\Activate.ps1"

# Run FastAPI with Uvicorn
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
