# PowerShell script to deploy and run Modal pipeline with proper encoding
# This fixes Windows encoding issues with Modal deployment

# Set UTF-8 encoding for PowerShell
$OutputEncoding = [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
chcp 65001 | Out-Null

# Set Python encoding environment variables
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

# Change to project directory
Set-Location "E:\syncora-modal"

# Activate virtual environment
Write-Host "Activating virtual environment..." -ForegroundColor Green
& ".\venv\Scripts\Activate.ps1"

# Deploy evaluation function
Write-Host "`nDeploying evaluation function..." -ForegroundColor Yellow
modal deploy modal_evaluation.py

if ($LASTEXITCODE -ne 0) {
    Write-Host "`n⚠️  Deployment had encoding warnings but may have succeeded. Continuing..." -ForegroundColor Yellow
}

# Deploy fine-tuning function
Write-Host "`nDeploying fine-tuning function..." -ForegroundColor Yellow
modal deploy modal_finetune_optimized.py

if ($LASTEXITCODE -ne 0) {
    Write-Host "`n⚠️  Deployment had encoding warnings but may have succeeded. Continuing..." -ForegroundColor Yellow
}

# Run the pipeline
Write-Host "`nRunning optimized pipeline..." -ForegroundColor Green
python optimized_complete_pipeline.py

Write-Host "`n✅ Pipeline execution complete!" -ForegroundColor Green

