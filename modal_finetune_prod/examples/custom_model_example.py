"""
Example: Fine-tuning Custom User Models

This shows how users can fine-tune their own models, not just pre-defined ones.
The system automatically detects the model architecture and configures LoRA accordingly.
"""
import modal
from modal_finetune_prod.app import submit_job

app = modal.App.lookup("finetune-prod")


def example_custom_hf_model():
    """
    Example 1: Fine-tune a custom model from HuggingFace Hub
    
    The user can provide any HuggingFace model ID, and the system will:
    1. Auto-detect the architecture
    2. Auto-detect target modules for LoRA
    3. Configure training accordingly
    """
    result = submit_job.remote(
        base_model="username/my-custom-model",  # User's own model
        dataset_name="my-dataset",
        epochs=3.0,
        batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        # target_modules will be auto-detected, but user can override:
        # target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "custom_module"],
    )
    
    print(f"✅ Job submitted for custom model: {result['job_id']}")
    return result


def example_custom_model_with_manual_targets():
    """
    Example 2: Custom model with manually specified target modules
    
    If auto-detection doesn't work, users can specify target_modules manually
    """
    result = submit_job.remote(
        base_model="my-org/special-architecture-model",
        dataset_name="my-dataset",
        epochs=3.0,
        # Manually specify which modules to target for LoRA
        target_modules=["attention.query", "attention.key", "attention.value", 
                       "mlp.gate", "mlp.up", "mlp.down"],
        batch_size=2,
        gradient_accumulation_steps=8,
    )
    
    print(f"✅ Job submitted with manual target modules: {result['job_id']}")
    return result


def example_validate_model_before_submission():
    """
    Example 3: Validate model compatibility before submitting job
    
    Users can check if their model will work before submitting
    """
    from modal_finetune_prod.model_utils import get_model_info, validate_model_for_unsloth
    
    model_name = "username/my-custom-model"
    
    # Get model information
    info = get_model_info(model_name)
    print(f"Model: {info['model_name']}")
    print(f"Architecture: {info['architecture']}")
    print(f"Target modules: {info['target_modules']}")
    print(f"Compatible: {info['is_compatible']}")
    if info['warning']:
        print(f"Warning: {info['warning']}")
    
    # Validate compatibility
    is_compatible, warning = validate_model_for_unsloth(model_name)
    if is_compatible:
        print(f"✅ Model is compatible!")
        if warning:
            print(f"   Note: {warning}")
    else:
        print(f"❌ Model may not be compatible")
    
    return info


def example_finetune_standard_model():
    """
    Example 4: Fine-tune a standard model (works as before)
    
    Pre-defined models still work exactly as before
    """
    result = submit_job.remote(
        base_model="unsloth/llama-3.1-8b-bnb-4bit",  # Standard model
        dataset_name="alpaca-cleaned",
        epochs=3.0,
        batch_size=2,
        gradient_accumulation_steps=8,
    )
    
    print(f"✅ Job submitted for standard model: {result['job_id']}")
    return result


if __name__ == "__main__":
    print("=" * 70)
    print("CUSTOM MODEL FINE-TUNING EXAMPLES")
    print("=" * 70)
    
    # Example: Validate a custom model
    print("\n1. Validating custom model...")
    info = example_validate_model_before_submission()
    
    # Example: Submit job with custom model
    print("\n2. Submitting job with custom model...")
    with app.run():
        result = example_custom_hf_model()
        print(f"\n✅ Job submitted: {result['job_id']}")
        print(f"   The system will auto-detect architecture and target modules")

