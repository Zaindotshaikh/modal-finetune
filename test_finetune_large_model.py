"""
Fine-tuning test with larger model (Mistral-7B-Instruct)
Includes proper evaluation and improvement report
"""
import modal

# Get the deployed function directly
finetune_job = modal.Function.from_name("finetune-prod", "finetune_job")


def test_large_model_finetune():
    """
    Test fine-tuning with:
    - Large model (Mistral-7B-Instruct) - better performance
    - Your train.jsonl dataset
    - Proper evaluation and improvement report
    """
    
    # Call the deployed function directly
    result = finetune_job.remote({
        "job_id": "mistral-7b-test-001",
        "dataset_name": "train",  # Your uploaded dataset
        "base_model": "mistralai/Mistral-7B-Instruct-v0.3",  # Large 7B model
        "epochs": 3.0,
        "batch_size": 2,  # Smaller batch for larger model
        "gradient_accumulation_steps": 8,  # Effective batch size = 2 * 8 = 16
        "learning_rate": 2e-4,
        "lora_r": 64,  # Higher rank for better adaptation
        "lora_alpha": 16,
        "max_seq_length": 2048,  # Longer sequences for better context
        "save_to_hf_hub": True,
        "hf_hub_model_id": "thezainshaikh/mistral-7b-finetuned",  # Update with your HF username
        "wandb_project": "mistral-7b-finetune",
        "eval_strategy": "steps",
        "eval_steps": 50,  # Evaluate every 50 steps
        "save_steps": 100,
    })
    
    print("\n" + "="*70)
    print("✅ FINE-TUNING JOB SUBMITTED!")
    print("="*70)
    print(f"Job ID: {result['job_id']}")
    print(f"Status: {result['status']}")
    print(f"\n📊 Monitor progress:")
    print(f"   - Modal Dashboard: https://modal.com/apps")
    print(f"   - WandB: https://wandb.ai (if configured)")
    print(f"\n⏱️  Expected time: 2-4 hours (3 epochs, 7B model)")
    print(f"💰 Estimated cost: $4-8 (A100 GPU)")
    print(f"\n📦 Model will be uploaded to: {result.get('hf_hub_url', 'N/A')}")
    
    return result


if __name__ == "__main__":
    print("🚀 Starting fine-tuning with large model...")
    print("   Model: Mistral-7B-Instruct-v0.3 (7B parameters)")
    print("   Dataset: train.jsonl (your data)")
    print("   Epochs: 3")
    print("   Learning Rate: 2e-4")
    print("   LoRA r=64, alpha=16")
    print()
    
    result = test_large_model_finetune()
    
    print(f"\n✅ Done! Job ID: {result['job_id']}")
    print(f"📊 Check evaluation report in trainer output")

