"""
Main Modal App for Production Fine-Tuning Pipeline
Handles job submission, queue management, and worker orchestration
"""
import os
import modal
import uuid
from typing import Optional
from modal_finetune_prod.config import FineTuneConfig
from modal_finetune_prod.trainer import run_finetune
from modal_finetune_prod.image import image

# Create Modal app
app = modal.App("finetune-prod")

# Modal Volumes for datasets and checkpoints
volume_datasets = modal.Volume.from_name("finetune-datasets", create_if_missing=True)
volume_checkpoints = modal.Volume.from_name("finetune-checkpoints", create_if_missing=True)

# Modal Queue for job orchestration
job_queue = modal.Queue.from_name("finetune-jobs", create_if_missing=True)

# Secrets
secrets = [
    modal.Secret.from_name("huggingface-credentials", required_keys=["HUGGINGFACE_TOKEN"]),
]

# Optional: WandB (for monitoring - highly recommended but not required)
try:
    secrets.append(modal.Secret.from_name("wandb-key", required_keys=["WANDB_API_KEY"]))
except Exception:
    pass  # WandB is optional - will be handled gracefully in trainer.py

# Note: AWS credentials for S3 are NOT included here
# If you need S3 later, add: modal.Secret.from_name("aws-creds", required_keys=["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"])


@app.function(
    image=image,
    # GPU Options (change based on your needs):
    # - Budget testing: gpu="T4" ($0.59/hr) or gpu="L4" ($0.80/hr)
    # - Recommended: gpu="A100" ($2.10-2.50/hr) - best balance of speed/cost
    # - Production: gpu="H100" ($3.95/hr) for maximum performance
    gpu="A100",  # A100 - faster training, reasonable cost
    timeout=86400,  # 24 hours max (Modal limit: 86400s = 24h)
    volumes={
        "/datasets": volume_datasets,
        "/checkpoints": volume_checkpoints,
    },
    secrets=secrets,
    scaledown_window=300,  # 5 minutes (renamed from container_idle_timeout)
)
def finetune_job(config_dict: dict) -> dict:
    """
    Main fine-tuning function (runs on GPU)
    
    Args:
        config_dict: Dictionary representation of FineTuneConfig
        
    Returns:
        Dictionary with job results
    """
    config = FineTuneConfig(**config_dict)
    return run_finetune(config)


@app.function(
    image=image,
    timeout=86400,  # 24 hours max (Modal limit)
)
def submit_job(
    base_model: str,
    dataset_name: str,
    job_id: Optional[str] = None,
    user_id: Optional[str] = None,
    epochs: float = 3.0,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 8,
    learning_rate: float = 2e-4,
    lora_r: int = 64,
    lora_alpha: int = 16,
    max_seq_length: int = 4096,
    s3_output_path: Optional[str] = None,
    save_to_hf_hub: bool = False,
    hf_hub_model_id: Optional[str] = None,
    wandb_project: str = "modal-finetune-prod",
    **kwargs
) -> dict:
    """
    Submit a fine-tuning job to the queue
    
    This is the main entry point for your backend/API
    
    Args:
        base_model: Base model identifier (e.g., "unsloth/llama-3.1-8b-bnb-4bit")
        dataset_name: Dataset name in Modal Volume
        job_id: Optional job ID (auto-generated if not provided)
        user_id: Optional user ID for multi-tenancy
        epochs: Number of training epochs
        batch_size: Per-device batch size
        gradient_accumulation_steps: Gradient accumulation steps
        learning_rate: Learning rate
        lora_r: LoRA rank
        lora_alpha: LoRA alpha
        max_seq_length: Maximum sequence length
        s3_output_path: Optional S3 path for output (s3://bucket/path/)
        save_to_hf_hub: Whether to save to HuggingFace Hub
        hf_hub_model_id: HuggingFace Hub model ID (if save_to_hf_hub=True)
        wandb_project: WandB project name
        **kwargs: Additional FineTuneConfig parameters
        
    Returns:
        Dictionary with job_id and status
    """
    if job_id is None:
        job_id = f"ft-{uuid.uuid4().hex[:12]}"
    
    config = FineTuneConfig(
        job_id=job_id,
        user_id=user_id,
        base_model=base_model,
        dataset_name=dataset_name,
        epochs=epochs,
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        max_seq_length=max_seq_length,
        s3_output_path=s3_output_path,
        save_to_hf_hub=save_to_hf_hub,
        hf_hub_model_id=hf_hub_model_id,
        wandb_project=wandb_project,
        **kwargs
    )
    
    # Add job to queue
    job_queue.put(config.__dict__)
    
    return {
        "job_id": job_id,
        "status": "queued",
        "message": f"Job {job_id} added to queue"
    }


@app.function(
    image=image,
    gpu="A100",  # A100 - faster training, reasonable cost
    max_containers=4,  # Max 4 concurrent jobs (renamed from concurrency_limit)
    timeout=86400,  # 24 hours max (Modal limit)
    volumes={
        "/datasets": volume_datasets,
        "/checkpoints": volume_checkpoints,
    },
    secrets=secrets,
)
def process_queue(config_dict: dict) -> dict:
    """
    Worker function that processes jobs from the queue
    
    This processes jobs from the queue - call this manually or set up a scheduler
    """
    return finetune_job(config_dict)


@app.function(
    image=image,
    timeout=300,
)
def get_job_status(job_id: str) -> dict:
    """
    Get status of a fine-tuning job
    
    Args:
        job_id: Job ID to check
        
    Returns:
        Dictionary with job status and metadata
    """
    checkpoint_dir = f"/checkpoints/{job_id}"
    
    # Check if checkpoint exists
    trainer_state_path = f"{checkpoint_dir}/trainer_state.json"
    final_adapter_path = f"{checkpoint_dir}/final_adapter"
    
    status = "unknown"
    if os.path.exists(final_adapter_path):
        status = "completed"
    elif os.path.exists(trainer_state_path):
        status = "in_progress"
    else:
        status = "queued"
    
    return {
        "job_id": job_id,
        "status": status,
        "checkpoint_dir": checkpoint_dir if os.path.exists(checkpoint_dir) else None,
    }


@app.function(
    image=image,
    timeout=60,
)
@modal.asgi_app()
def web():
    """
    Web API for job submission and status checks
    """
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    
    webapp = FastAPI(title="Modal Fine-Tuning API")
    
    class JobRequest(BaseModel):
        base_model: str
        dataset_name: str
        job_id: Optional[str] = None
        epochs: float = 3.0
        batch_size: int = 2
        gradient_accumulation_steps: int = 8
        learning_rate: float = 2e-4
        lora_r: int = 64
        lora_alpha: int = 16
        max_seq_length: int = 4096
        s3_output_path: Optional[str] = None
        save_to_hf_hub: bool = False
        hf_hub_model_id: Optional[str] = None
    
    @webapp.get("/health")
    def health():
        return {"status": "ok", "service": "modal-finetune-prod"}
    
    @webapp.post("/jobs")
    def create_job(request: JobRequest):
        """Submit a new fine-tuning job"""
        try:
            result = submit_job.remote(**request.dict())
            return result
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    @webapp.get("/jobs/{job_id}")
    def get_job(job_id: str):
        """Get job status"""
        try:
            result = get_job_status.remote(job_id)
            return result
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    return webapp

