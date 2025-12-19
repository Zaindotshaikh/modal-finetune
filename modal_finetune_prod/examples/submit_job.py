"""
Example: How to submit a fine-tuning job
This is how your backend/API would trigger a job
"""
import modal
from modal_finetune_prod.app import submit_job

# Connect to deployed app
app = modal.App.lookup("finetune-prod", create_if_missing=False)

# Example 1: Basic job submission
def example_basic_job():
    """Submit a basic fine-tuning job"""
    result = submit_job.remote(
        base_model="unsloth/llama-3.1-8b-bnb-4bit",
        dataset_name="alpaca-cleaned",
        epochs=3.0,
        batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
    )
    
    print(f"Job submitted: {result}")
    print(f"Job ID: {result['job_id']}")
    print(f"Status: {result['status']}")
    return result


# Example 2: Advanced job with S3 output
def example_advanced_job():
    """Submit a job with S3 output and HuggingFace Hub upload"""
    result = submit_job.remote(
        base_model="unsloth/llama-3.1-8b-bnb-4bit",
        dataset_name="openhermes-2.5",
        epochs=3.0,
        batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        lora_r=64,
        lora_alpha=16,
        max_seq_length=4096,
        s3_output_path="s3://my-finetune-bucket/users/alice123/",
        save_to_hf_hub=True,
        hf_hub_model_id="alice/llama-3.1-8b-custom",
        wandb_project="alice-finetune",
    )
    
    print(f"Job submitted: {result}")
    return result


# Example 3: Using the web API
def example_web_api():
    """Submit job via web API"""
    import requests
    
    # Get the web endpoint URL from Modal dashboard
    # Or use: modal app show finetune-prod
    api_url = "https://YOUR_USERNAME--finetune-prod-web.modal.run"
    
    response = requests.post(
        f"{api_url}/jobs",
        json={
            "base_model": "unsloth/llama-3.1-8b-bnb-4bit",
            "dataset_name": "alpaca-cleaned",
            "epochs": 3.0,
            "batch_size": 2,
            "gradient_accumulation_steps": 8,
            "learning_rate": 2e-4,
        }
    )
    
    result = response.json()
    print(f"Job submitted via API: {result}")
    return result


if __name__ == "__main__":
    # Run example
    with app.run():
        result = example_basic_job()
        print(f"\n✅ Job submitted successfully!")
        print(f"   Job ID: {result['job_id']}")
        print(f"   Check status: modal function call finetune-prod get_job_status --job-id {result['job_id']}")

