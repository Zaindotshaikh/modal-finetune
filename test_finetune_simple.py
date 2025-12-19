"""
Simple test script for fine-tuning with different base models
Perfect for testing the pipeline quickly and cheaply
"""
import modal

# Get the deployed function directly
finetune_job = modal.Function.from_name("finetune-prod", "finetune_job")


# Popular model options - choose one:
MODEL_OPTIONS = {
    # Small & Fast (for quick testing)
    "tinyllama": {
        "model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "size": "1.1B",
        "batch_size": 4,
        "gradient_accumulation_steps": 4,
        "lora_r": 16,
        "lora_alpha": 32,
        "max_seq_length": 512,
        "learning_rate": 5e-4,
        "time": "30-60 min",
        "cost": "$0.50-$1.00",
    },
    # Medium & Balanced (recommended)
    "llama3.2-3b": {
        "model_id": "unsloth/llama-3.2-3b-bnb-4bit",
        "size": "3B",
        "batch_size": 4,
        "gradient_accumulation_steps": 4,
        "lora_r": 32,
        "lora_alpha": 64,
        "max_seq_length": 1024,
        "learning_rate": 2e-4,
        "time": "1-2 hours",
        "cost": "$1-2",
    },
    # Large & Powerful (best quality)
    "llama3.1-8b": {
        "model_id": "unsloth/llama-3.1-8b-bnb-4bit",
        "size": "8B",
        "batch_size": 2,
        "gradient_accumulation_steps": 8,
        "lora_r": 64,
        "lora_alpha": 16,
        "max_seq_length": 2048,
        "learning_rate": 2e-4,
        "time": "2-4 hours",
        "cost": "$4-8",
    },
    # Mistral (great for instruction following)
    "mistral-7b": {
        "model_id": "unsloth/Mistral-7B-Instruct-v0.3-bnb-4bit",
        "size": "7B",
        "batch_size": 2,
        "gradient_accumulation_steps": 8,
        "lora_r": 64,
        "lora_alpha": 16,
        "max_seq_length": 2048,
        "learning_rate": 2e-4,
        "time": "2-4 hours",
        "cost": "$4-8",
    },
    # Qwen2 (multilingual support)
    "qwen2-7b": {
        "model_id": "unsloth/Qwen2-7B-Instruct-bnb-4bit",
        "size": "7B",
        "batch_size": 2,
        "gradient_accumulation_steps": 8,
        "lora_r": 64,
        "lora_alpha": 16,
        "max_seq_length": 2048,
        "learning_rate": 2e-4,
        "time": "2-4 hours",
        "cost": "$4-8",
    },
}


def test_simple_finetune(model_choice: str = "llama3.2-3b"):
    """
    Test fine-tuning with different base models
    
    Args:
        model_choice: One of "tinyllama", "llama3.2-3b", "llama3.1-8b", "mistral-7b", "qwen2-7b"
    """
    
    if model_choice not in MODEL_OPTIONS:
        raise ValueError(f"Invalid model choice. Options: {list(MODEL_OPTIONS.keys())}")
    
    model_config = MODEL_OPTIONS[model_choice]
    
    # Generate job ID based on model
    job_id = f"{model_choice}-test-001"
    hf_model_id = f"thezainshaikh/{model_choice}-finetuned"  # Update with your HF username
    
    # Call the deployed function directly (no app.run() needed)
    result = finetune_job.remote({
        "job_id": job_id,
        "dataset_name": "train",  # Your uploaded dataset
        "base_model": model_config["model_id"],
        "epochs": 3.0,
        "batch_size": model_config["batch_size"],
        "gradient_accumulation_steps": model_config["gradient_accumulation_steps"],
        "learning_rate": model_config["learning_rate"],
        "lora_r": model_config["lora_r"],
        "lora_alpha": model_config["lora_alpha"],
        "max_seq_length": model_config["max_seq_length"],
        "save_to_hf_hub": True,
        "hf_hub_model_id": hf_model_id,
        "wandb_project": f"test-{model_choice}",
        "eval_strategy": "steps",
        "eval_steps": 50,
        "save_steps": 100,
    })
    
    print("\n" + "="*70)
    print("✅ FINE-TUNING JOB SUBMITTED!")
    print("="*70)
    print(f"Job ID: {result['job_id']}")
    print(f"Status: {result['status']}")
    print(f"Model: {model_config['model_id']} ({model_config['size']})")
    print(f"\n📊 Monitor progress:")
    print(f"   - Modal Dashboard: https://modal.com/apps")
    print(f"   - WandB: https://wandb.ai (if configured)")
    print(f"\n⏱️  Expected time: {model_config['time']} (3 epochs)")
    print(f"💰 Estimated cost: {model_config['cost']} (A100 GPU)")
    
    return result


if __name__ == "__main__":
    # ============================================================
    # CHANGE THIS TO USE A DIFFERENT MODEL:
    # Options: "tinyllama", "llama3.2-3b", "llama3.1-8b", "mistral-7b", "qwen2-7b"
    # ============================================================
    SELECTED_MODEL = "qwen2-7b"  # Using Qwen2-7B (multilingual support)
    
    model_config = MODEL_OPTIONS[SELECTED_MODEL]
    
    print("🚀 Starting fine-tuning...")
    print(f"   Model: {model_config['model_id']} ({model_config['size']})")
    print(f"   Dataset: train.jsonl (your data)")
    print(f"   Epochs: 3")
    print(f"   Learning Rate: {model_config['learning_rate']}")
    print(f"   LoRA r={model_config['lora_r']}, alpha={model_config['lora_alpha']}")
    print(f"   Max Sequence Length: {model_config['max_seq_length']}")
    print()
    
    result = test_simple_finetune(SELECTED_MODEL)
    
    print(f"\n✅ Done! Job ID: {result['job_id']}")
    
    # Display evaluation report if available
    if "improvement_report" in result:
        print("\n" + "="*70)
        print("📊 EVALUATION REPORT")
        print("="*70)
        import json
        print(json.dumps(result["improvement_report"], indent=2))
        print("="*70)
    
    print(f"\n💡 To use a different model, change SELECTED_MODEL in the script!")
    print(f"\n📋 View evaluation results:")
    print(f"   1. Modal Dashboard: https://modal.com/apps (check logs)")
    print(f"   2. WandB: https://wandb.ai (if configured)")
    print(f"   3. Returned result dictionary (see above)")

