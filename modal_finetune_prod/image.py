"""
Modal Image Definition with CUDA/PyTorch/FlashAttention Support
Production-ready image with all dependencies pre-built
"""
import modal

# Base image with CUDA support
# Using Modal's recommended approach: start with CUDA-enabled base
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "git",
        "git-lfs",
        "wget",
        "curl",
        "build-essential",
    )
    .pip_install(
        # Core ML libraries (pinned versions for stability)
        "torch>=2.4.0",
        "torchvision>=0.19.0",  # Required by Unsloth
        "transformers>=4.40.0",
        "accelerate>=0.30.0",
        "datasets>=2.18.0",
        "trl>=0.8.0",
        
        # Unsloth - the fast fine-tuning library
        "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git",
        
        # Monitoring and logging
        "wandb>=0.16.0",
        
        # Storage
        "boto3>=1.34.0",
        "s3fs>=2024.2.0",
        
        # Utilities
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "pyyaml>=6.0",
        "tqdm>=4.66.0",
        
        # HuggingFace Hub
        "huggingface_hub>=0.20.0",
        
        # For dataset processing
        "pyarrow>=14.0.0",
        "fastparquet>=2024.2.0",
    )
    .env({
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",  # Faster downloads
        "PYTHONPATH": "/root",  # Add /root to Python path so imports work
        "TORCH_COMPILE_DISABLE": "1",  # Disable torch.compile globally (conflicts with Unsloth)
        "UNSLOTH_COMPILE_DISABLE": "1",  # Disable Unsloth's auto-compiler
        "UNSLOTH_USE_FUSED_LOSS": "0",  # Disable Unsloth's fused loss (use standard PyTorch loss)
    })
    .run_commands(
        # Add modal_finetune_prod to Python path
        "echo '/root' >> /etc/environment",
    )
    .run_commands(
        # Pre-download common models to cache (optional, speeds up cold starts)
        # "python -c 'from unsloth import FastLanguageModel; FastLanguageModel.from_pretrained(\"unsloth/llama-3.1-8b-bnb-4bit\", max_seq_length=4096)' || true",
    )
    # Add the modal_finetune_prod package to the image LAST (as required by Modal)
    .add_local_dir("modal_finetune_prod", remote_path="/root/modal_finetune_prod")
)

# Alternative: Use a pre-built CUDA image if available
# This would be ideal but requires custom Docker image
# For now, we rely on pip-installed wheels that include CUDA binaries

