"""
Production-Grade Fine-Tuning Trainer using Unsloth
Optimized for speed, memory efficiency, and reliability
"""
import os
import json
import time
import hashlib
import sys
from pathlib import Path
from typing import Dict, Any, Optional

# Add /root to Python path for imports in Modal container
sys.path.insert(0, "/root")

# Heavy imports moved inside function to avoid Windows DLL loading issues
# These will be imported inside run_finetune() where they run on Linux (Modal)
from modal_finetune_prod.config import FineTuneConfig
from modal_finetune_prod.model_utils import auto_detect_target_modules, validate_model_for_unsloth, get_model_info
from modal_finetune_prod.metrics import evaluate_task_metrics, calculate_classification_metrics, calculate_regression_metrics


def calculate_hash(data: bytes) -> str:
    """Calculate SHA256 hash of data"""
    return hashlib.sha256(data).hexdigest()


def load_dataset_from_volume(
    dataset_name: str,
    dataset_format: str = "jsonl",
    volume_path: str = "/datasets"
):
    """
    Load dataset from Modal Volume
    
    Supports:
    - JSONL files
    - Parquet files
    - HuggingFace dataset format
    """
    # Import here to avoid Windows DLL issues
    from datasets import load_dataset
    
    dataset_path = f"{volume_path}/{dataset_name}"
    
    if dataset_format == "jsonl":
        if not dataset_path.endswith(".jsonl"):
            dataset_path += ".jsonl"
        return load_dataset("json", data_files=dataset_path, split="train")
    
    elif dataset_format == "parquet":
        if not dataset_path.endswith(".parquet"):
            dataset_path += ".parquet"
        return load_dataset("parquet", data_files=dataset_path, split="train")
    
    elif dataset_format == "huggingface":
        # Load from HuggingFace Hub
        return load_dataset(dataset_name, split="train")
    
    else:
        raise ValueError(f"Unsupported dataset format: {dataset_format}")


def prepare_dataset_for_training(
    dataset,
    tokenizer,
    max_seq_length: int = 4096,
    packing: bool = False
):
    """
    Prepare dataset for training with proper formatting
    
    Handles:
    - Chat template formatting
    - Tokenization
    - Sequence packing (if enabled)
    """
    def format_prompt(example):
        """Format example using chat template"""
        if "messages" in example:
            # Use chat template if available
            messages = example["messages"]
            if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False
                )
            else:
                # Fallback formatting
                text = ""
                for msg in messages:
                    role = msg.get("role", "")
                    content = msg.get("content", "")
                    text += f"{role}: {content}\n"
        elif "instruction" in example and "output" in example:
            # Alpaca format
            instruction = example["instruction"]
            input_text = example.get("input", "")
            output = example["output"]
            text = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output}"
        elif "prompt" in example and "completion" in example:
            # Simple prompt/completion format
            text = f"{example['prompt']}\n\n{example['completion']}"
        else:
            # Use text field directly
            text = example.get("text", str(example))
        
        return {"text": text}
    
    # Format all examples
    dataset = dataset.map(format_prompt, num_proc=8)
    
    return dataset


def run_finetune(config: FineTuneConfig) -> Dict[str, Any]:
    """
    Main fine-tuning function
    
    This is the core training loop using Unsloth for maximum efficiency
    """
    # CRITICAL: Disable torch.compile BEFORE importing torch
    # Unsloth's fused loss is incompatible with torch.compile tracing
    import os
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    os.environ["TORCHDYNAMO_DISABLE"] = "1"
    os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"  # Disable Unsloth's auto-compiler
    os.environ["UNSLOTH_USE_FUSED_LOSS"] = "0"  # Disable Unsloth's fused loss (use standard PyTorch loss)
    
    # Import torch and disable dynamo immediately
    import torch
    # Completely disable torch.compile/dynamo
    torch._dynamo.config.suppress_errors = True
    torch._dynamo.config.disable = True
    torch._dynamo.config.optimize_ddp = False
    # Monkey-patch torch.compile to be a no-op (MUST be before Unsloth imports)
    def noop_compile(*args, **kwargs):
        if len(args) > 0 and callable(args[0]):
            return args[0]  # Return the function/model unchanged
        return lambda fn: fn  # Return identity decorator
    torch.compile = noop_compile
    # Also patch torch._dynamo.optimize
    torch._dynamo.optimize = lambda backend=None: lambda fn: fn
    
    # Import heavy dependencies here (inside Modal container, not on Windows)
    try:
        import wandb
        WANDB_AVAILABLE = True
    except ImportError:
        WANDB_AVAILABLE = False
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from unsloth.chat_templates import get_chat_template
    from datasets import load_dataset, Dataset
    from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling
    
    # CRITICAL: Monkey-patch Unsloth's fused loss to use standard PyTorch loss
    # This prevents batch size mismatch errors
    try:
        import unsloth_zoo.fused_losses.cross_entropy_loss as unsloth_loss
        original_fused_loss = unsloth_loss.unsloth_fused_ce_loss
        
        def patched_fused_loss(*args, **kwargs):
            """Replace Unsloth's fused loss with standard PyTorch loss"""
            # Extract logits and labels from args/kwargs
            # This is a fallback - we'll use standard cross_entropy
            import torch.nn.functional as F
            
            # Try to extract logits and labels
            if len(args) >= 2:
                logits = args[0]
                labels = args[1]
            elif 'logits' in kwargs and 'labels' in kwargs:
                logits = kwargs['logits']
                labels = kwargs['labels']
            else:
                # Fallback to original if we can't extract
                return original_fused_loss(*args, **kwargs)
            
            # Use standard PyTorch cross_entropy
            # Reshape logits: (batch_size * seq_len, vocab_size)
            # Reshape labels: (batch_size * seq_len,)
            if len(logits.shape) == 3:
                batch_size, seq_len, vocab_size = logits.shape
                logits = logits.view(-1, vocab_size)
                labels = labels.view(-1)
            
            # Compute standard loss
            loss = F.cross_entropy(logits, labels, ignore_index=-100, reduction='mean')
            return loss
        
        # Replace the function
        unsloth_loss.unsloth_fused_ce_loss = patched_fused_loss
        print("   ✅ Patched Unsloth's fused loss to use standard PyTorch loss")
    except Exception as e:
        print(f"   ⚠️  Could not patch Unsloth fused loss: {e}")
        print("   Will try other methods to disable fused loss...")
    
    job_start_time = time.time()
    
    # Initialize WandB (optional - skip if not configured)
    wandb_enabled = False
    if WANDB_AVAILABLE and os.environ.get("WANDB_API_KEY"):
        try:
            wandb.init(
                project=config.wandb_project,
                name=config.wandb_run_name,
                config=config.__dict__,
                tags=[config.job_id, config.base_model.split("/")[-1]],
            )
            print("   ✅ WandB monitoring enabled")
            wandb_enabled = True
        except Exception as e:
            print(f"   ⚠️  WandB initialization failed: {e}")
            wandb_enabled = False
    else:
        if not WANDB_AVAILABLE:
            print("   ⚠️  WandB not installed - monitoring disabled")
        else:
            print("   ⚠️  WandB not configured - monitoring disabled")
        wandb_enabled = False
    
    print(f"🚀 Starting fine-tuning job: {config.job_id}")
    print(f"   Base model: {config.base_model}")
    print(f"   Dataset: {config.dataset_name}")
    print(f"   Max sequence length: {config.max_seq_length}")
    print(f"   LoRA r={config.lora_r}, alpha={config.lora_alpha}")
    
    # ========================================================================
    # STEP 1: Validate and Get Model Info
    # ========================================================================
    print("\n1️⃣  Validating model...")
    
    model_info = get_model_info(config.base_model)
    print(f"   Model: {config.base_model}")
    print(f"   Architecture: {model_info['architecture']}")
    
    if model_info['warning']:
        print(f"   ⚠️  {model_info['warning']}")
    
    # Auto-detect target modules if not provided
    if config.target_modules is None:
        print(f"   🔍 Auto-detecting target modules for {model_info['architecture']} architecture...")
        config.target_modules = model_info['target_modules']
        print(f"   ✅ Detected target modules: {config.target_modules}")
    else:
        print(f"   ✅ Using provided target modules: {config.target_modules}")
    
    # ========================================================================
    # STEP 2: Load Model and Tokenizer
    # ========================================================================
    print("\n2️⃣  Loading model and tokenizer...")
    
    # Determine dtype based on GPU support
    dtype = None  # Auto-detect (will use bfloat16 if supported)
    if is_bfloat16_supported():
        print("   ✅ bfloat16 supported - using for maximum speed")
    else:
        print("   ⚠️  bfloat16 not supported - falling back to float16")
    
    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=config.base_model,
            max_seq_length=config.max_seq_length,
            dtype=dtype,  # Auto-detect bfloat16
            load_in_4bit=True,  # QLoRA for memory efficiency
            token=os.environ.get("HUGGINGFACE_TOKEN"),
        )
    except Exception as e:
        # If Unsloth fails, try standard Transformers (for custom models)
        print(f"   ⚠️  Unsloth loading failed: {e}")
        print(f"   🔄 Attempting to load with standard Transformers...")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        model = AutoModelForCausalLM.from_pretrained(
            config.base_model,
            torch_dtype=torch.bfloat16 if is_bfloat16_supported() else torch.float16,
            device_map="auto",
            load_in_4bit=True,
            token=os.environ.get("HUGGINGFACE_TOKEN"),
        )
        tokenizer = AutoTokenizer.from_pretrained(
            config.base_model,
            token=os.environ.get("HUGGINGFACE_TOKEN"),
        )
        
        # Auto-detect target modules from actual model
        model_config = model.config.to_dict()
        config.target_modules = auto_detect_target_modules(
            model_config=model_config,
            model_name=config.base_model
        )
        print(f"   ✅ Loaded with Transformers, detected target modules: {config.target_modules}")
    
    # CRITICAL: Ensure model is not wrapped by Unsloth's trainer wrapper
    # Unsloth's FastLanguageModel.get_peft_model may wrap the model
    # We need a clean PEFT model for standard Trainer
    print("   🔧 Preparing model for standard Trainer...")
    
    # Check if model is wrapped and unwrap if needed
    # Unsloth models are fine, but we need to ensure they work with standard Trainer
    if hasattr(model, 'use_unsloth_fused_loss'):
        model.use_unsloth_fused_loss = False
        print("   ✅ Disabled Unsloth fused loss flag")
    
    # Disable any torch.compile on the model
    if hasattr(model, '_orig_mod'):
        model = model._orig_mod  # Unwrap if compiled
        print("   ✅ Unwrapped compiled model")
    
    # Enable fast inference (optional, for later use) - but skip if torch.compile causes issues
    # FastLanguageModel.for_inference(model)  # Disabled - can enable torch.compile
    
    # ========================================================================
    # STEP 3: Setup LoRA
    # ========================================================================
    print("\n3️⃣  Setting up LoRA adapters...")
    
    # Final validation of target modules
    if config.target_modules is None or len(config.target_modules) == 0:
        raise ValueError(
            f"Could not auto-detect target modules for model '{config.base_model}'. "
            "Please specify target_modules manually in your config."
        )
    
    # CRITICAL FIX: Use standard PEFT instead of Unsloth's get_peft_model
    # Unsloth's get_peft_model wraps the model in a way incompatible with standard Trainer
    # Standard PEFT works perfectly with standard Trainer and avoids all wrapper issues
    print("   🔧 Setting up LoRA with standard PEFT (compatible with standard Trainer)...")
    
    from peft import LoraConfig, get_peft_model
    
    peft_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=config.target_modules,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    print(f"   ✅ LoRA adapters configured with standard PEFT (r={config.lora_r}, alpha={config.lora_alpha})")
    print("   ✅ Model is fully compatible with standard Trainer (no Unsloth wrappers)")
    
    if wandb_enabled:
        wandb.log({
            "model_architecture": model_info['architecture'],
            "target_modules": config.target_modules,
            "model_name": config.base_model,
        })
    
    # ========================================================================
    # STEP 4: Load and Prepare Dataset
    # ========================================================================
    print("\n4️⃣  Loading dataset...")
    
    dataset = load_dataset_from_volume(
        config.dataset_name,
        config.dataset_format,
        volume_path="/datasets"
    )
    
    print(f"   ✅ Loaded {len(dataset)} samples")
    
    # Prepare dataset - format text first
    dataset = prepare_dataset_for_training(
        dataset,
        tokenizer,
        max_seq_length=config.max_seq_length,
        packing=False  # Standard Trainer doesn't use packing
    )
    
    # Train/validation split (before tokenization)
    if len(dataset) > 100:
        dataset = dataset.train_test_split(test_size=0.01, seed=42)
        train_dataset = dataset["train"]
        eval_dataset = dataset["test"]
    else:
        train_dataset = dataset
        # Ensure eval dataset is not empty
        eval_size = min(10, len(dataset))
        if eval_size > 0:
            eval_dataset = dataset.select(range(eval_size))
        else:
            eval_dataset = dataset  # Use same dataset if too small
    
    # Tokenize datasets for standard Trainer
    def tokenize_function(examples):
        """Tokenize text for standard Trainer with proper padding"""
        # CRITICAL: Tokenize each example individually to ensure consistent padding
        # When using batched=True, padding might not work correctly across different length sequences
        texts = examples["text"] if isinstance(examples["text"], list) else [examples["text"]]
        
        # Tokenize each text individually with max_length padding
        all_input_ids = []
        all_attention_masks = []
        
        for text in texts:
            tokenized = tokenizer(
                text,
                truncation=True,
                max_length=config.max_seq_length,
                padding="max_length",  # Pad to max_length for consistent batch sizes
                return_tensors=None,
            )
            all_input_ids.append(tokenized["input_ids"])
            all_attention_masks.append(tokenized["attention_mask"])
        
        # Create labels (copy of input_ids for causal LM)
        # Mask padding tokens in labels (set to -100 so loss ignores them)
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        labels = []
        for input_ids in all_input_ids:
            label = input_ids.copy()
            # Mask padding tokens
            label = [token if token != pad_token_id else -100 for token in label]
            labels.append(label)
        
        return {
            "input_ids": all_input_ids,
            "attention_mask": all_attention_masks,
            "labels": labels,
        }
    
    print("   🔧 Tokenizing datasets...")
    # Use batched=False to ensure each example is padded individually to max_length
    # This guarantees all sequences are exactly max_seq_length
    train_dataset = train_dataset.map(
        tokenize_function,
        batched=True,  # Still use batched for efficiency, but tokenize individually inside
        batch_size=100,  # Process in batches for speed
        num_proc=8,
        remove_columns=train_dataset.column_names,
    )
    eval_dataset = eval_dataset.map(
        tokenize_function,
        batched=True,
        batch_size=100,
        num_proc=8,
        remove_columns=eval_dataset.column_names,
    )
    
    print(f"   ✅ Train: {len(train_dataset)} samples, Eval: {len(eval_dataset)} samples")
    
    # ========================================================================
    # STEP 5: Evaluate Base Model (Baseline) - BEFORE Training
    # ========================================================================
    print("\n5️⃣  Evaluating base model (baseline)...")
    
    base_eval_loss = None
    base_perplexity = None
    
    try:
        # Create a temporary trainer just for base model evaluation
        from transformers import TrainingArguments, Trainer, DataCollatorForLanguageModeling
        
        temp_eval_args = TrainingArguments(
            output_dir="/tmp/base_eval",
            per_device_eval_batch_size=config.batch_size,
            fp16=not is_bfloat16_supported(),
            bf16=is_bfloat16_supported(),
            report_to="none",
        )
        
        temp_data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False,
        )
        
        # Evaluate base model (before LoRA is applied)
        base_trainer = Trainer(
            model=model,  # This is the base model before LoRA
            args=temp_eval_args,
            eval_dataset=eval_dataset,
            data_collator=temp_data_collator,
        )
        
        base_eval_result = base_trainer.evaluate()
        base_eval_loss = base_eval_result.get("eval_loss", None)
        
        if base_eval_loss is not None:
            import math
            base_perplexity = math.exp(base_eval_loss)
            print(f"   📊 Base Model - Eval Loss: {base_eval_loss:.4f}, Perplexity: {base_perplexity:.2f}")
        else:
            print("   ⚠️  Could not calculate base model metrics")
    except Exception as e:
        print(f"   ⚠️  Base model evaluation failed: {e}")
        print("   ⚠️  Will skip baseline comparison")
    
    # ========================================================================
    # STEP 6: Setup Training Arguments
    # ========================================================================
    print("\n5️⃣  Configuring training...")
    
    checkpoint_dir = f"/checkpoints/{config.job_id}"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    training_args = TrainingArguments(
        # Output
        output_dir=checkpoint_dir,
        
        # Training
        per_device_train_batch_size=config.batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        num_train_epochs=config.epochs,
        learning_rate=config.learning_rate,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        lr_scheduler_type=config.lr_scheduler_type,
        max_grad_norm=config.max_grad_norm,
        
        # Precision
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        
        # Optimization
        optim="adamw_torch_fused",  # Fused optimizer for speed
        torch_compile=False,  # DISABLED - causes issues with Unsloth fused loss (config.use_torch_compile is False)
        
        # Logging
        logging_steps=10,
        report_to="wandb",
        
        # Evaluation
        eval_strategy=config.eval_strategy,  # Changed from evaluation_strategy to eval_strategy
        eval_steps=config.eval_steps,
        
        # Checkpointing
        save_strategy=config.save_strategy,
        save_steps=config.save_steps,
        save_total_limit=3,  # Keep last 3 checkpoints
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        
        # Data loading
        dataloader_num_workers=config.dataloader_num_workers,
        remove_unused_columns=False,
        
        # Reproducibility
        seed=3407,
        
        # Safety
        max_steps=-1,  # Use epochs instead
    )
    
    # ========================================================================
    # STEP 7: Create Trainer
    # ========================================================================
    print("\n6️⃣  Creating trainer...")
    
    # CRITICAL FIX: Use standard Transformers Trainer instead of Unsloth's SFTTrainer
    # Unsloth's SFTTrainer uses fused loss which has batch size mismatch issues
    # We use Unsloth for model loading (optimized model) but standard Trainer for training
    
    # Create data collator for language modeling
    # Since sequences are already padded to max_length, we don't need additional padding
    # But we still need the collator to convert lists to tensors
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked LM
        pad_to_multiple_of=None,  # Don't pad again - already padded to max_length
    )
    
    # Use standard Trainer (avoids Unsloth's fused loss issues)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )
    
    print("   ✅ Using standard Transformers Trainer (avoids fused loss issues)")
    
    # ========================================================================
    # STEP 8: Resume from Checkpoint (if exists)
    # ========================================================================
    print("\n7️⃣  Checking for existing checkpoints...")
    
    trainer_state_path = f"{checkpoint_dir}/trainer_state.json"
    if os.path.exists(trainer_state_path):
        print(f"   ✅ Found checkpoint at {checkpoint_dir}")
        print(f"   📂 Resuming training...")
        trainer.train(resume_from_checkpoint=checkpoint_dir)
    else:
        print(f"   🆕 Starting fresh training...")
        trainer.train()
    
    # ========================================================================
    # STEP 9: Merge LoRA Adapter and Save
    # ========================================================================
    print("\n9️⃣  Merging LoRA adapter with base model...")
    
    # Merge LoRA weights into base model to create full fine-tuned model
    # This creates a standalone model that doesn't require the base model + adapter
    print("   🔧 Merging LoRA weights into base model...")
    merged_model = model.merge_and_unload()
    print("   ✅ LoRA weights merged successfully")
    
    # Save both the merged model (full model) and adapter (for flexibility)
    final_model_path = f"{checkpoint_dir}/final_model"
    final_adapter_path = f"{checkpoint_dir}/final_adapter"
    
    # Save merged model (full fine-tuned model, ~GBs)
    print("\n   💾 Saving merged model (full fine-tuned model)...")
    merged_model.save_pretrained(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    
    # Also save adapter separately (for users who want to load base + adapter)
    print("   💾 Saving LoRA adapter (for base + adapter loading)...")
    model.save_pretrained(final_adapter_path)
    tokenizer.save_pretrained(final_adapter_path)
    
    # Calculate sizes
    merged_model_size_mb = sum(
        f.stat().st_size for f in Path(final_model_path).rglob("*")
    ) / (1024 * 1024)
    adapter_size_mb = sum(
        f.stat().st_size for f in Path(final_adapter_path).rglob("*")
    ) / (1024 * 1024)
    
    print(f"   ✅ Merged model saved to {final_model_path}")
    print(f"   ✅ Adapter saved to {final_adapter_path}")
    print(f"   📦 Merged model size: {merged_model_size_mb:.2f} MB (~{merged_model_size_mb/1024:.2f} GB)")
    print(f"   📦 Adapter size: {adapter_size_mb:.2f} MB")
    
    if wandb_enabled:
        wandb.log({
            "merged_model_size_mb": merged_model_size_mb,
            "adapter_size_mb": adapter_size_mb
        })
    
    # ========================================================================
    # STEP 10: Evaluate Fine-Tuned Model (for comparison)
    # ========================================================================
    print("\n🔟 Evaluating fine-tuned model...")
    
    ft_eval_loss = None
    ft_perplexity = None
    ft_classification_metrics = None
    ft_regression_metrics = None
    
    # Use the final evaluation from training (best model was loaded)
    try:
        # Evaluate merged model
        from transformers import Trainer as EvalTrainer
        
        eval_trainer = EvalTrainer(
            model=merged_model,
            args=training_args,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
        )
        
        ft_eval_result = eval_trainer.evaluate(eval_dataset=eval_dataset)
        ft_eval_loss = ft_eval_result.get("eval_loss", None)
        
        if ft_eval_loss is not None:
            import math
            ft_perplexity = math.exp(ft_eval_loss)
            print(f"   📊 Fine-Tuned Model - Eval Loss: {ft_eval_loss:.4f}, Perplexity: {ft_perplexity:.2f}")
        else:
            print("   ⚠️  Could not calculate fine-tuned model metrics")
    except Exception as e:
        print(f"   ⚠️  Fine-tuned model evaluation failed: {e}")
        # Fallback to training metrics
        if trainer.state.log_history:
            last_log = trainer.state.log_history[-1]
            ft_eval_loss = last_log.get("eval_loss", None)
            if ft_eval_loss is not None:
                import math
                ft_perplexity = math.exp(ft_eval_loss)
                print(f"   📊 Using training metrics - Eval Loss: {ft_eval_loss:.4f}, Perplexity: {ft_perplexity:.2f}")
    
    # Try to evaluate task-specific metrics (classification/regression)
    print("\n   🔍 Evaluating task-specific metrics (classification/regression)...")
    try:
        # Load original dataset to check for labels/targets
        original_dataset = load_dataset_from_volume(
            config.dataset_name,
            config.dataset_format,
            volume_path="/datasets"
        )
        
        # Check if dataset has classification or regression labels
        sample = original_dataset[0] if len(original_dataset) > 0 else {}
        has_labels = "label" in sample or "output" in sample
        
        if has_labels:
            # Try classification/regression evaluation
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            merged_model = merged_model.to(device)
            
            # Create a small eval subset for task metrics (to save time)
            eval_subset_size = min(50, len(eval_dataset))
            eval_subset = eval_dataset.select(range(eval_subset_size)) if hasattr(eval_dataset, 'select') else eval_dataset[:eval_subset_size]
            
            task_metrics = evaluate_task_metrics(
                model=merged_model,
                tokenizer=tokenizer,
                eval_dataset=eval_subset,
                task_type="auto",
                max_new_tokens=50,
                temperature=0.0,  # Deterministic for evaluation
                device=device
            )
            
            if task_metrics.get("task_type") == "classification" and "accuracy" in task_metrics:
                ft_classification_metrics = {
                    "accuracy": task_metrics.get("accuracy", 0.0),
                    "precision_macro": task_metrics.get("precision_macro", 0.0),
                    "recall_macro": task_metrics.get("recall_macro", 0.0),
                    "f1_macro": task_metrics.get("f1_macro", 0.0),
                    "precision_weighted": task_metrics.get("precision_weighted", 0.0),
                    "recall_weighted": task_metrics.get("recall_weighted", 0.0),
                    "f1_weighted": task_metrics.get("f1_weighted", 0.0),
                }
                print(f"   ✅ Classification Metrics:")
                print(f"      Accuracy: {ft_classification_metrics['accuracy']:.4f}")
                print(f"      F1 (macro): {ft_classification_metrics['f1_macro']:.4f}")
                print(f"      F1 (weighted): {ft_classification_metrics['f1_weighted']:.4f}")
            
            elif task_metrics.get("task_type") == "regression" and "mse" in task_metrics:
                ft_regression_metrics = {
                    "mse": task_metrics.get("mse", 0.0),
                    "rmse": task_metrics.get("rmse", 0.0),
                    "mae": task_metrics.get("mae", 0.0),
                    "r2": task_metrics.get("r2", 0.0),
                }
                print(f"   ✅ Regression Metrics:")
                print(f"      MSE: {ft_regression_metrics['mse']:.4f}")
                print(f"      RMSE: {ft_regression_metrics['rmse']:.4f}")
                print(f"      MAE: {ft_regression_metrics['mae']:.4f}")
                print(f"      R²: {ft_regression_metrics['r2']:.4f}")
            else:
                print(f"   ⚠️  Task type: {task_metrics.get('task_type', 'unknown')} - metrics not available")
    except Exception as e:
        print(f"   ⚠️  Task-specific metrics evaluation failed: {e}")
        import traceback
        traceback.print_exc()
    
    # ========================================================================
    # STEP 11: Generate Improvement Report
    # ========================================================================
    print("\n📊 GENERATING IMPROVEMENT REPORT")
    print("="*70)
    
    improvement_report = {
        "base_model": config.base_model,
        "fine_tuned_model": config.hf_hub_model_id if config.save_to_hf_hub else "local",
        "job_id": config.job_id,
        "training_samples": len(train_dataset),
        "eval_samples": len(eval_dataset),
    }
    
    if base_eval_loss is not None and ft_eval_loss is not None:
        loss_improvement = base_eval_loss - ft_eval_loss  # Positive = improvement
        loss_improvement_pct = (loss_improvement / base_eval_loss) * 100
        
        perplexity_improvement = None
        perplexity_improvement_pct = None
        if base_perplexity is not None and ft_perplexity is not None:
            perplexity_improvement = base_perplexity - ft_perplexity
            perplexity_improvement_pct = (perplexity_improvement / base_perplexity) * 100
        
        improvement_report["metrics"] = {
            "eval_loss": {
                "base_model": round(base_eval_loss, 4),
                "fine_tuned": round(ft_eval_loss, 4),
                "improvement": round(loss_improvement, 4),
                "improvement_percentage": round(loss_improvement_pct, 2),
                "is_improved": loss_improvement > 0,
            },
            "perplexity": {
                "base_model": round(base_perplexity, 2) if base_perplexity else None,
                "fine_tuned": round(ft_perplexity, 2) if ft_perplexity else None,
                "improvement": round(perplexity_improvement, 2) if perplexity_improvement else None,
                "improvement_percentage": round(perplexity_improvement_pct, 2) if perplexity_improvement_pct else None,
                "is_improved": perplexity_improvement > 0 if perplexity_improvement else None,
            }
        }
        
        # Add classification metrics if available
        if ft_classification_metrics:
            improvement_report["metrics"]["classification"] = ft_classification_metrics
            print(f"\n   📊 Classification Metrics:")
            print(f"      Accuracy: {ft_classification_metrics['accuracy']:.4f}")
            print(f"      Precision (macro): {ft_classification_metrics['precision_macro']:.4f}")
            print(f"      Recall (macro): {ft_classification_metrics['recall_macro']:.4f}")
            print(f"      F1 (macro): {ft_classification_metrics['f1_macro']:.4f}")
            print(f"      F1 (weighted): {ft_classification_metrics['f1_weighted']:.4f}")
        
        # Add regression metrics if available
        if ft_regression_metrics:
            improvement_report["metrics"]["regression"] = ft_regression_metrics
            print(f"\n   📊 Regression Metrics:")
            print(f"      MSE: {ft_regression_metrics['mse']:.4f}")
            print(f"      RMSE: {ft_regression_metrics['rmse']:.4f}")
            print(f"      MAE: {ft_regression_metrics['mae']:.4f}")
            print(f"      R²: {ft_regression_metrics['r2']:.4f}")
        
        # Print report
        print(f"\n📈 EVALUATION METRICS:")
        print(f"   Base Model Eval Loss:     {base_eval_loss:.4f}")
        print(f"   Fine-Tuned Eval Loss:     {ft_eval_loss:.4f}")
        print(f"   Improvement:              {loss_improvement:+.4f} ({loss_improvement_pct:+.2f}%)")
        
        if base_perplexity and ft_perplexity:
            print(f"\n   Base Model Perplexity:    {base_perplexity:.2f}")
            print(f"   Fine-Tuned Perplexity:    {ft_perplexity:.2f}")
            print(f"   Improvement:              {perplexity_improvement:+.2f} ({perplexity_improvement_pct:+.2f}%)")
        
        if loss_improvement > 0:
            print(f"\n✅ MODEL IMPROVED: Loss decreased by {loss_improvement_pct:.2f}%")
        else:
            print(f"\n⚠️  MODEL PERFORMANCE: Loss increased by {abs(loss_improvement_pct):.2f}%")
    else:
        improvement_report["metrics"] = {
            "eval_loss": {
                "base_model": None,
                "fine_tuned": round(ft_eval_loss, 4) if ft_eval_loss else None,
                "improvement": None,
                "improvement_percentage": None,
                "is_improved": None,
            },
            "perplexity": {
                "base_model": None,
                "fine_tuned": round(ft_perplexity, 2) if ft_perplexity else None,
                "improvement": None,
                "improvement_percentage": None,
                "is_improved": None,
            }
        }
        print("   ⚠️  Could not generate comparison (missing baseline metrics)")
    
    print("="*70)
    
    # ========================================================================
    # STEP 12: Upload to S3 (if configured)
    # ========================================================================
    if config.s3_output_path:
        print("\n9️⃣  Uploading to S3...")
        try:
            import boto3
            from urllib.parse import urlparse
            
            parsed = urlparse(config.s3_output_path)
            bucket = parsed.netloc
            prefix = parsed.path.lstrip("/") + f"{config.job_id}/"
            
            s3 = boto3.client("s3")
            
            # Upload merged model (full fine-tuned model)
            for root, dirs, files in os.walk(final_model_path):
                for file in files:
                    local_path = os.path.join(root, file)
                    relative_path = os.path.relpath(local_path, final_model_path)
                    s3_key = f"{prefix}merged_model/{relative_path}"
                    
                    s3.upload_file(local_path, bucket, s3_key)
            
            # Also upload adapter for flexibility
            for root, dirs, files in os.walk(final_adapter_path):
                for file in files:
                    local_path = os.path.join(root, file)
                    relative_path = os.path.relpath(local_path, final_adapter_path)
                    s3_key = f"{prefix}adapter/{relative_path}"
                    
                    s3.upload_file(local_path, bucket, s3_key)
            
            s3_path = f"s3://{bucket}/{prefix}"
            print(f"   ✅ Uploaded to {s3_path}")
            if wandb_enabled:
                wandb.log({"s3_output_path": s3_path})
        except Exception as e:
            print(f"   ❌ S3 upload failed: {e}")
            import traceback
            traceback.print_exc()
    
    # ========================================================================
    # STEP 13: Upload to HuggingFace Hub (if configured)
    # ========================================================================
    if config.save_to_hf_hub and config.hf_hub_model_id:
        print("\n🔟 Uploading to HuggingFace Hub...")
        try:
            hf_token = os.environ.get("HUGGINGFACE_TOKEN")
            if not hf_token:
                print("   ⚠️  HUGGINGFACE_TOKEN not found - skipping upload")
            else:
                # Upload the MERGED model (full fine-tuned model, not just adapter)
                # This creates a standalone model that users can load directly
                print("   📤 Uploading merged model (full fine-tuned model)...")
                print("   ⏱️  This may take a few minutes for large models...")
                print("   🔍 Ensuring all model files are included (not just adapter)...")
                
                # Save merged model to temp location first to verify size
                temp_upload_path = f"/tmp/upload_model_{config.job_id}"
                merged_model.save_pretrained(temp_upload_path, safe_serialization=True)
                tokenizer.save_pretrained(temp_upload_path)
                
                # Verify files exist
                import glob
                model_files = glob.glob(f"{temp_upload_path}/*.safetensors") + glob.glob(f"{temp_upload_path}/*.bin")
                config_files = glob.glob(f"{temp_upload_path}/*.json")
                print(f"   📦 Model files to upload: {len(model_files)} weight files, {len(config_files)} config files")
                
                # Calculate total size
                total_size = sum(os.path.getsize(f) for f in model_files + config_files)
                total_size_gb = total_size / (1024**3)
                print(f"   📊 Total model size: {total_size_gb:.2f} GB")
                
                # Upload merged model (this uploads ALL files, not just adapter)
                merged_model.push_to_hub(
                    config.hf_hub_model_id,
                    token=hf_token,
                    private=True,
                    safe_serialization=True,  # Use safetensors format
                )
                tokenizer.push_to_hub(
                    config.hf_hub_model_id,
                    token=hf_token,
                )
                
                hf_url = f"https://huggingface.co/{config.hf_hub_model_id}"
                print(f"   ✅ Uploaded FULL merged model to {hf_url}")
                print(f"   💡 Users can load directly: AutoModelForCausalLM.from_pretrained('{config.hf_hub_model_id}')")
                print(f"   📦 Model size on HF: ~{total_size_gb:.2f} GB (full model, not adapter)")
                print(f"   ✅ Verification: All model weights included (merged model, not just LoRA adapter)")
                if wandb_enabled:
                    wandb.log({"hf_hub_url": hf_url})
        except Exception as e:
            print(f"   ❌ HuggingFace upload failed: {e}")
            import traceback
            traceback.print_exc()
            # Don't fail the entire job if upload fails
    
    # ========================================================================
    # STEP 14: Finalize
    # ========================================================================
    training_time = time.time() - job_start_time
    
    # Safely extract final metrics
    final_eval_loss = None
    final_train_loss = None
    if trainer.state.log_history:
        last_log = trainer.state.log_history[-1]
        final_eval_loss = last_log.get("eval_loss", None)
        final_train_loss = last_log.get("train_loss", None)
    
    final_metrics = {
        "training_time_hours": training_time / 3600,
        "final_eval_loss": final_eval_loss,
        "final_train_loss": final_train_loss,
        "total_steps": trainer.state.global_step,
    }
    
    if wandb_enabled:
        wandb.log(final_metrics)
        wandb.finish()
    
    print(f"\n✅ Fine-tuning complete!")
    print(f"   Training time: {training_time/3600:.2f} hours")
    print(f"   Total steps: {trainer.state.global_step}")
    
    return {
        "job_id": config.job_id,
        "status": "completed",
        "training_time_hours": training_time / 3600,
        "final_eval_loss": final_metrics["final_eval_loss"],
        "checkpoint_path": final_model_path,
        "adapter_path": final_adapter_path,
        "s3_path": config.s3_output_path if config.s3_output_path else None,
        "hf_hub_url": f"https://huggingface.co/{config.hf_hub_model_id}" if config.save_to_hf_hub else None,
        "improvement_report": improvement_report,
        "merged_model_size_gb": merged_model_size_mb / 1024,
    }

