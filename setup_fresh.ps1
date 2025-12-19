# Fresh Setup Script for Modal Evaluation Pipeline
# Run this script to set up everything from scratch

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "🚀 MODAL EVALUATION PIPELINE SETUP" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Step 1: Check Python version
Write-Host "📋 Step 1: Checking Python version..." -ForegroundColor Yellow
$python312 = Get-Command python3.12 -ErrorAction SilentlyContinue
$python311 = Get-Command python3.11 -ErrorAction SilentlyContinue
$python = Get-Command python -ErrorAction SilentlyContinue

if ($python312) {
    $pythonCmd = "python3.12"
    Write-Host "✅ Found Python 3.12" -ForegroundColor Green
} elseif ($python311) {
    $pythonCmd = "python3.11"
    Write-Host "✅ Found Python 3.11" -ForegroundColor Green
} elseif ($python) {
    $version = & python --version 2>&1
    Write-Host "⚠️  Using default Python: $version" -ForegroundColor Yellow
    Write-Host "   Make sure it's Python 3.11 or 3.12 (not 3.14+)" -ForegroundColor Yellow
    $pythonCmd = "python"
} else {
    Write-Host "❌ Python not found! Please install Python 3.11 or 3.12" -ForegroundColor Red
    exit 1
}

# Step 2: Remove old venv if exists
Write-Host ""
Write-Host "📋 Step 2: Cleaning up old virtual environment..." -ForegroundColor Yellow
if (Test-Path "venv") {
    Write-Host "   Removing old venv..." -ForegroundColor Gray
    Remove-Item -Recurse -Force venv
    Write-Host "✅ Old venv removed" -ForegroundColor Green
} else {
    Write-Host "✅ No old venv found" -ForegroundColor Green
}

# Step 3: Create new venv
Write-Host ""
Write-Host "📋 Step 3: Creating virtual environment..." -ForegroundColor Yellow
& $pythonCmd -m venv venv
if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ Virtual environment created" -ForegroundColor Green
} else {
    Write-Host "❌ Failed to create virtual environment" -ForegroundColor Red
    exit 1
}

# Step 4: Activate venv
Write-Host ""
Write-Host "📋 Step 4: Activating virtual environment..." -ForegroundColor Yellow
& .\venv\Scripts\Activate.ps1
if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ Virtual environment activated" -ForegroundColor Green
} else {
    Write-Host "⚠️  Could not activate venv automatically" -ForegroundColor Yellow
    Write-Host "   Please run manually: .\venv\Scripts\Activate.ps1" -ForegroundColor Yellow
}

# Step 5: Upgrade pip
Write-Host ""
Write-Host "📋 Step 5: Upgrading pip..." -ForegroundColor Yellow
& python -m pip install --upgrade pip --quiet
if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ pip upgraded" -ForegroundColor Green
} else {
    Write-Host "⚠️  pip upgrade failed, continuing anyway..." -ForegroundColor Yellow
}

# Step 6: Install dependencies
Write-Host ""
Write-Host "📋 Step 6: Installing dependencies..." -ForegroundColor Yellow
Write-Host "   This may take 5-10 minutes..." -ForegroundColor Gray
& pip install -r requirements.txt
if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ Dependencies installed" -ForegroundColor Green
} else {
    Write-Host "❌ Failed to install dependencies" -ForegroundColor Red
    exit 1
}

# Step 7: Verify Modal installation
Write-Host ""
Write-Host "📋 Step 7: Verifying Modal installation..." -ForegroundColor Yellow
& python -c "import modal; print('Modal version:', modal.__version__)" 2>&1
if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ Modal is installed" -ForegroundColor Green
} else {
    Write-Host "❌ Modal installation verification failed" -ForegroundColor Red
    exit 1
}

# Step 8: Check Modal authentication
Write-Host ""
Write-Host "📋 Step 8: Checking Modal authentication..." -ForegroundColor Yellow
$modalToken = & modal token show 2>&1
if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ Modal is authenticated" -ForegroundColor Green
} else {
    Write-Host "⚠️  Modal is not authenticated" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "   Please run: modal token new" -ForegroundColor Cyan
    Write-Host "   This will open a browser for you to log in." -ForegroundColor Gray
}

# Final summary
Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "✅ SETUP COMPLETE!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "📝 Next steps:" -ForegroundColor Yellow
Write-Host "   1. If Modal is not authenticated, run: modal token new" -ForegroundColor White
Write-Host "   2. (Optional) Set HuggingFace token: " -ForegroundColor White
Write-Host "      `$env:HUGGINGFACE_TOKEN = 'hf_your_token_here'" -ForegroundColor Gray
Write-Host "   3. Verify setup: python setup_modal.py" -ForegroundColor White
Write-Host "   4. Run pipeline: python together_ai_eval_pipeline.py" -ForegroundColor White
Write-Host ""

