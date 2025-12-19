# Production Fine-Tuning Pipeline Setup Script
# Run this script to set up everything needed

Write-Host "=" * 70
Write-Host "PRODUCTION FINE-TUNING PIPELINE SETUP"
Write-Host "=" * 70
Write-Host ""

# Check if venv exists
if (-not (Test-Path venv)) {
    Write-Host "❌ Virtual environment not found!"
    Write-Host "Creating virtual environment..."
    python -m venv venv
    Write-Host "✅ Virtual environment created"
}

# Activate venv
Write-Host "Activating virtual environment..."
& .\venv\Scripts\Activate.ps1

# Install Modal if not installed
Write-Host ""
Write-Host "Checking Modal installation..."
$modalInstalled = python -c "import modal; print('installed')" 2>$null
if (-not $modalInstalled) {
    Write-Host "Installing Modal..."
    pip install modal
    Write-Host "✅ Modal installed"
} else {
    Write-Host "✅ Modal already installed"
}

Write-Host ""
Write-Host "=" * 70
Write-Host "STEP 1: Modal Authentication"
Write-Host "=" * 70
Write-Host "If you haven't authenticated with Modal yet, run:"
Write-Host "  modal token new"
Write-Host ""

$tokenCheck = modal token show 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "⚠️  Modal not authenticated yet. Please run: modal token new"
} else {
    Write-Host "✅ Modal authenticated"
}

Write-Host ""
Write-Host "=" * 70
Write-Host "STEP 2: Creating Secrets"
Write-Host "=" * 70

# WandB Secret
Write-Host ""
Write-Host "Creating WandB secret..."
modal secret create wandb-key WANDB_API_KEY=32aed75b64743e06a5d60e9d3499f4642a41e893
if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ WandB secret created"
} else {
    Write-Host "⚠️  WandB secret may already exist or failed to create"
}

# HuggingFace Secret
Write-Host ""
Write-Host "Creating HuggingFace secret..."
Write-Host "⚠️  You need to provide your HuggingFace token!"
Write-Host "Get it from: https://huggingface.co/settings/tokens"
Write-Host ""
$hfToken = Read-Host "Enter your HuggingFace token (or press Enter to skip)"
if ($hfToken) {
    modal secret create hf-token HF_TOKEN=$hfToken
    if ($LASTEXITCODE -eq 0) {
        Write-Host "✅ HuggingFace secret created"
    } else {
        Write-Host "⚠️  HuggingFace secret may already exist"
    }
} else {
    Write-Host "⚠️  Skipped HuggingFace secret - you'll need to create it later:"
    Write-Host "   modal secret create hf-token HF_TOKEN=your_token_here"
}

Write-Host ""
Write-Host "=" * 70
Write-Host "STEP 3: Creating Volumes"
Write-Host "=" * 70

# Check if volumes exist
Write-Host ""
Write-Host "Creating datasets volume..."
modal volume create finetune-datasets --size 2048
if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ Datasets volume created"
} else {
    Write-Host "⚠️  Datasets volume may already exist"
}

Write-Host ""
Write-Host "Creating checkpoints volume..."
modal volume create finetune-checkpoints --size 4096
if ($LASTEXITCODE -eq 0) {
    Write-Host "✅ Checkpoints volume created"
} else {
    Write-Host "⚠️  Checkpoints volume may already exist"
}

Write-Host ""
Write-Host "=" * 70
Write-Host "STEP 4: Deploy App"
Write-Host "=" * 70
Write-Host ""
Write-Host "Ready to deploy! Run:"
Write-Host "  modal deploy modal_finetune_prod/app.py"
Write-Host ""

Write-Host "=" * 70
Write-Host "SETUP SUMMARY"
Write-Host "=" * 70
Write-Host ""
Write-Host "✅ WandB secret: Created"
if ($hfToken) {
    Write-Host "✅ HuggingFace secret: Created"
} else {
    Write-Host "⬜ HuggingFace secret: Need to create manually"
}
Write-Host "✅ Volumes: Created (or already exist)"
Write-Host ""
Write-Host "Next steps:"
Write-Host "1. If not authenticated: modal token new"
Write-Host "2. If HF token missing: modal secret create hf-token HF_TOKEN=your_token"
Write-Host "3. Deploy: modal deploy modal_finetune_prod/app.py"
Write-Host "4. Test: python modal_finetune_prod/examples/submit_job.py"
Write-Host ""

