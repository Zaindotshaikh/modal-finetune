"""
Configuration and constants for production fine-tuning pipeline
"""
from dataclasses import dataclass
from typing import Optional, List
from enum import Enum


class ModelFamily(str, Enum):
    """Supported model families (for reference/validation)"""
    _3_1 = "llama-3.1"
    LLAMA_3_2 = "llama-3.2"
    MISTRAL = "mistral"
    QWEN2 = "qwen2"
    PHILLAMA3 = "phi3"
    CUSTOM = "custom"  # User-provided custom models


@dataclass
class FineTuneConfig:
    """Fine-tuning job configuration"""
    # Required fields (no defaults) - must come first
    job_id: str
    dataset_name: str  # Key in Modal Volume
    
    # Optional fields (with defaults) - must come after required fields
    user_id: Optional[str] = None
    
    # Model configuration
    base_model: str = "unsloth/llama-3.1-8b-bnb-4bit"  # Any HuggingFace model ID or path
    # Examples:
    # - "unsloth/llama-3.1-8b-bnb-4bit" (pre-quantized, recommended)
    # - "meta-llama/Llama-3.1-8B-Instruct" (full precision)
    # - "mistralai/Mistral-7B-Instruct-v0.3" (custom model)
    # - "username/my-custom-model" (user's own model)
    # - "/path/to/local/model" (local path, if available)
    max_seq_length: int = 4096
    model_source: str = "huggingface"  # "huggingface", "local", "s3", "volume"
    
    # Dataset configuration
    dataset_format: str = "jsonl"  # jsonl, parquet, or huggingface
    
    # LoRA configuration
    lora_r: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    target_modules: Optional[List[str]] = None  # Auto-detect if None
    
    # Training hyperparameters
    epochs: float = 3.0
    batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    lr_scheduler_type: str = "cosine"
    max_grad_norm: float = 0.3
    
    # Evaluation
    eval_strategy: str = "steps"
    eval_steps: int = 200
    save_strategy: str = "steps"
    save_steps: int = 400  # Must be a multiple of eval_steps (200 * 2 = 400)
    
    # Advanced options
    use_flash_attention_2: bool = True
    use_torch_compile: bool = False  # Disabled - causes issues with Unsloth fused loss
    use_gradient_checkpointing: bool = True
    packing: bool = False  # Unsloth handles packing internally
    dataloader_num_workers: int = 4
    
    # Storage
    s3_output_path: Optional[str] = None  # s3://bucket/path/
    save_to_hf_hub: bool = False
    hf_hub_model_id: Optional[str] = None
    
    # Monitoring
    wandb_project: str = "modal-finetune-prod"
    wandb_run_name: Optional[str] = None
    
    # Evaluation
    enable_task_metrics: bool = True  # Enable classification/regression metrics
    task_type: str = "auto"  # "auto", "classification", "regression", "generation"
    
    # Safety
    max_training_hours: float = 48.0
    max_cost_usd: Optional[float] = None
    
    def __post_init__(self):
        """Set defaults after initialization"""
        if self.wandb_run_name is None:
            self.wandb_run_name = self.job_id
        
        # target_modules will be auto-detected in trainer if None
        # This allows custom models to work without manual configuration


# Supported base models (pre-quantized for efficiency)
SUPPORTED_MODELS = {
    "llama-3.1-8b": "unsloth/llama-3.1-8b-bnb-4bit",
    "llama-3.1-70b": "unsloth/llama-3.1-70b-bnb-4bit",
    "llama-3.2-3b": "unsloth/llama-3.2-3b-bnb-4bit",
    "mistral-7b": "unsloth/Mistral-7B-Instruct-v0.3-bnb-4bit",
    "qwen2-7b": "unsloth/Qwen2-7B-Instruct-bnb-4bit",
}

