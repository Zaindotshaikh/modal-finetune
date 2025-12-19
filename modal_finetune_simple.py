"""
SIMPLE APPROACH: Fine-tune and evaluate in same container
- Fine-tune model
- Evaluate using IN-MEMORY model (no save/reload)
- Use exact same evaluation pattern as working base model evaluation
"""

import modal
import os
import json
import hashlib
import random
import numpy as np
from typing import Dict, Any, Optional

app = modal.App("syncora-finetune-simple")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy==1.24.3",
        "scipy>=1.10.0",
        "torch==2.1.0",
        "transformers==4.35.0",
        "datasets==2.14.0",
        "accelerate==0.24.1",
        "peft==0.7.0",
        "bitsandbytes==0.41.0",
        "sentencepiece==0.1.99",
        "protobuf==4.25.0",
        "evaluate>=0.4.0",
        "pyarrow==14.0.1",
        "huggingface_hub>=0.16.4,<1.0.0",
        "pandas>=2.0.0",
        "requests>=2.31.0",
    )
    .env({"TOKENIZERS_PARALLELISM": "false"})
)


def set_deterministic_environment():
    """Set random seeds for reproducibility"""
    import torch
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def calculate_hash(data: bytes) -> str:
    """Calculate SHA-256 hash"""
    return hashlib.sha256(data).hexdigest()


def load_test_set(test_set_path: str, test_data_inline: Optional[str] = None) -> list:
    """Load test set - supports JSONL file with messages format"""
    # If inline data provided, write to temp file first
    if test_data_inline:
        temp_test_path = "/tmp/test_data.jsonl"
        with open(temp_test_path, "w", encoding="utf-8") as f:
            f.write(test_data_inline)
        test_set_path = temp_test_path
    
    # Load from JSONL file (messages format)
    if test_set_path.endswith(".jsonl"):
        test_data = []
        with open(test_set_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    # Keep messages format for evaluation
                    test_data.append(item)
        return test_data
    elif test_set_path == "gsm8k" or test_set_path == "openai/gsm8k":
        # Fallback to GSM8K if needed
        import requests
        import pandas as pd
        import tempfile
        
        print(f"   Loading GSM8K test dataset...")
        url = "https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/train-00000-of-00001.parquet"
        response = requests.get(url, timeout=120, stream=True)
        response.raise_for_status()
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.parquet') as tmp_file:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    tmp_file.write(chunk)
            tmp_path = tmp_file.name
        
        try:
            df = pd.read_parquet(tmp_path)
            subset_df = df.head(150)
            random.seed(42)
            indices = list(range(len(subset_df)))
            random.shuffle(indices)
            test_indices = sorted(indices[:20])
            test_df = subset_df.iloc[test_indices]
            test_data = [{"input": row['question'], "output": row['answer']} for _, row in test_df.iterrows()]
        finally:
            try:
                os.unlink(tmp_path)
            except:
                pass
        return test_data
    else:
        raise ValueError(f"Unsupported test set: {test_set_path}")


@app.function(
    image=image,
    gpu="A100",
    timeout=7200,
    secrets=[modal.Secret.from_name("huggingface-credentials", required_keys=["HUGGINGFACE_TOKEN"])],
)
def run_finetune_and_eval_simple(
    base_model_id: str = "gpt2",
    train_file_path: str = "train.jsonl",
    train_data_inline: Optional[str] = None,
    test_set_path: str = "test.jsonl",
    test_data_inline: Optional[str] = None,
    num_epochs: int = 3,
    learning_rate: float = 1e-5,
    batch_size: int = 8,
    use_lora: bool = False,  # Match Together.ai: Full fine-tuning
    lr_scheduler_type: str = "linear",  # Match Together.ai
    warmup_ratio: float = 0,  # Match Together.ai
    max_grad_norm: float = 1,  # Match Together.ai
    weight_decay: float = 0,  # Match Together.ai
    metric: str = "perplexity",
    max_length: int = 512,
    eval_batch_size: int = 4,
) -> Dict[str, Any]:
    """
    SIMPLE APPROACH:
    1. Fine-tune model
    2. Evaluate using IN-MEMORY model (no save/reload)
    3. Use EXACT same evaluation pattern as working base model
    """
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        TrainingArguments,
        Trainer,
        DataCollatorForLanguageModeling,
    )
    
    set_deterministic_environment()
    
    # ========================================================================
    # STEP 1: Fine-tune
    # ========================================================================
    print("1️⃣  FINE-TUNING MODEL...")
    
    # Load base model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.float32,  # Use float32 for stability
        device_map="auto" if device.type == "cuda" else None,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # Ensure tokenizer padding is set correctly
    tokenizer.padding_side = "right"
    
    # Check if tokenizer has chat template
    has_chat_template = hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None
    if has_chat_template:
        print("   ✅ Tokenizer has chat template")
    else:
        print("   ⚠️  Tokenizer has no chat template, using fallback")
    
    # Apply LoRA if requested (but Together.ai uses Full fine-tuning, so use_lora=False by default)
    if use_lora:
        from peft import LoraConfig, get_peft_model, TaskType
        print("   Applying LoRA...")
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=["c_attn", "c_proj", "c_fc"],
            bias="none",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        print("   ✅ LoRA applied")
    else:
        print("   Using Full Fine-tuning (matching Together.ai)")
    
    # Load training data from train.jsonl (messages format)
    print(f"   Loading training data from: {train_file_path}...")
    if train_data_inline:
        # Write inline data to temp file
        temp_train_path = "/tmp/train_data.jsonl"
        with open(temp_train_path, "w", encoding="utf-8") as f:
            f.write(train_data_inline)
        train_file_path = temp_train_path
    
    # Load and parse JSONL file with messages format
    train_data = []
    with open(train_file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                if "messages" in item:
                    # Keep messages format for proper chat template usage
                    train_data.append({"messages": item["messages"]})
                else:
                    # Fallback for other formats
                    train_data.append(item)
    
    print(f"   ✅ Loaded {len(train_data)} training samples")
    
    # Check if tokenizer has chat template
    has_chat_template = hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None
    if has_chat_template:
        print("   ✅ Using model's chat template for formatting")
    else:
        print("   ⚠️  No chat template found, using fallback formatting")
    
    # Convert to HuggingFace Dataset
    from datasets import Dataset as HFDataset
    train_dataset_hf = HFDataset.from_list(train_data)
    
    def tokenize_function(examples):
        """Tokenize with proper chat template and loss masking"""
        messages_list = examples.get("messages", [])
        
        # Format texts using chat template or fallback
        texts = []
        assistant_starts = []  # Track where assistant response starts in each text
        
        for messages in messages_list:
            if isinstance(messages, list):
                if has_chat_template:
                    # Use chat template
                    formatted = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=False
                    )
                    texts.append(formatted)
                    
                    # Find where assistant message starts in the formatted text
                    # Tokenize user messages only to find the boundary
                    user_messages = [msg for msg in messages if msg.get("role") != "assistant"]
                    if user_messages:
                        user_text = tokenizer.apply_chat_template(
                            user_messages,
                            tokenize=False,
                            add_generation_prompt=False
                        )
                        # Count tokens in user part (approximate)
                        user_tokens = tokenizer.encode(user_text, add_special_tokens=False)
                        assistant_starts.append(len(user_tokens))
                    else:
                        assistant_starts.append(0)
                else:
                    # Fallback: manual formatting
                    parts = []
                    user_len = 0
                    for msg in messages:
                        if msg.get("role") == "user":
                            parts.append(f"User: {msg.get('content', '')}")
                            user_len += len(msg.get('content', ''))
                        elif msg.get("role") == "assistant":
                            parts.append(f"Assistant: {msg.get('content', '')}")
                    text = "\n".join(parts)
                    texts.append(text)
                    # Rough estimate: mask first 40% (user content is usually shorter)
                    assistant_starts.append(int(len(text) * 0.4))
            else:
                texts.append(str(messages))
                assistant_starts.append(0)
        
        # Tokenize all texts
        tokenized = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors=None,
        )
        
        # Create labels with proper masking
        labels = []
        input_ids_list = tokenized["input_ids"]
        
        for i, input_ids in enumerate(input_ids_list):
            label = input_ids.copy()
            
            # Mask user tokens (set to -100 so they're ignored in loss)
            # Only compute loss on assistant tokens
            if i < len(assistant_starts):
                mask_until = assistant_starts[i]
                # Account for special tokens at the start
                # Most models add BOS token, so we mask a bit more
                mask_until = min(mask_until + 2, len(label))  # +2 for BOS and formatting tokens
                
                # Mask everything before assistant response
                for j in range(mask_until):
                    if label[j] != tokenizer.pad_token_id:  # Don't mask padding
                        label[j] = -100
            else:
                # Fallback: mask first 30%
                mask_len = int(len(label) * 0.3)
                for j in range(mask_len):
                    if label[j] != tokenizer.pad_token_id:
                        label[j] = -100
            
            # Also mask padding tokens
            for j in range(len(label)):
                if label[j] == tokenizer.pad_token_id:
                    label[j] = -100
            
            labels.append(label)
        
        tokenized["labels"] = labels
        return tokenized
    
    tokenized_data = train_dataset_hf.map(tokenize_function, batched=True, remove_columns=train_dataset_hf.column_names)
    
    # Training - MATCHING TOGETHER.AI CONFIG EXACTLY
    training_args = TrainingArguments(
        output_dir="/tmp/finetuned_model",
        num_train_epochs=num_epochs,  # 3 (Together.ai)
        per_device_train_batch_size=batch_size,  # 8 (Together.ai)
        learning_rate=learning_rate,  # 1e-5 (Together.ai)
        fp16=False,  # Keep float32 for stability
        bf16=False,
        logging_steps=5,  # More frequent logging to see training progress
        save_strategy="no",
        report_to="none",
        logging_first_step=True,
        seed=42,
        max_grad_norm=max_grad_norm,  # 1 (Together.ai)
        warmup_ratio=warmup_ratio,  # 0 (Together.ai)
        weight_decay=weight_decay,  # 0 (Together.ai)
        lr_scheduler_type=lr_scheduler_type,  # "linear" (Together.ai)
        save_total_limit=1,
    )
    
    # Use standard data collator - labels are already set with masking
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked LM
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_data,
        data_collator=data_collator,
    )
    
    print("   Starting training...")
    trainer.train()
    print("   ✅ Training complete")
    
    # Merge LoRA weights if used
    if use_lora:
        print("   Merging LoRA weights...")
        model = model.merge_and_unload()
        print("   ✅ LoRA merged")
    
    model.eval()
    
    # ========================================================================
    # STEP 2: Evaluate using IN-MEMORY model (EXACT pattern from working evaluation)
    # ========================================================================
    print("\n2️⃣  EVALUATING FINE-TUNED MODEL (IN-MEMORY)...")
    
    # Load test set (supports messages format)
    test_data = load_test_set(test_set_path, test_data_inline)
    print(f"   ✅ Loaded {len(test_data)} test samples")
    
    # Calculate test set hash
    test_set_json = json.dumps(test_data, sort_keys=True)
    eval_set_hash = calculate_hash(test_set_json.encode())
    
    # Prepare test dataset (EXACT pattern from working modal_evaluation.py)
    from torch.utils.data import Dataset, DataLoader
    
    class TestDataset(Dataset):
        def __init__(self, data, tokenizer, max_length):
            self.data = data
            self.tokenizer = tokenizer
            self.max_length = max_length
        
        def __len__(self):
            return len(self.data)
        
        def __getitem__(self, idx):
            item = self.data[idx]
            # Handle different formats (same as modal_evaluation.py)
            if "input" in item:
                text = item["input"]
            elif "text" in item:
                text = item["text"]
            elif "messages" in item:
                # Chat format: extract user message and assistant response
                messages = item["messages"]
                user_msg = next((msg["content"] for msg in messages if msg.get("role") == "user"), None)
                assistant_msg = next((msg["content"] for msg in messages if msg.get("role") == "assistant"), None)
                # For perplexity, we use the full conversation as text
                if user_msg and assistant_msg:
                    text = f"{user_msg} {assistant_msg}"
                elif user_msg:
                    text = user_msg
                else:
                    text = str(messages)
            else:
                text = str(item)
            
            encoded = self.tokenizer(
                text,
                max_length=self.max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            return {
                "input_ids": encoded["input_ids"].squeeze(),
                "attention_mask": encoded["attention_mask"].squeeze(),
            }
    
    test_dataset = TestDataset(test_data, tokenizer, max_length)
    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
    )
    
    # Run evaluation (EXACT copy from working modal_evaluation.py)
    print("   Running evaluation...")
    total_loss = 0.0
    total_samples = 0
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            try:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                
                # Use labels parameter (same as working evaluation)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
                loss = outputs.loss
                
                if torch.isnan(loss) or torch.isinf(loss):
                    print(f"   ⚠️  Warning: Invalid loss at batch {batch_idx}: {loss.item()}")
                    continue
                
                batch_loss = loss.item()
                batch_size = input_ids.size(0)
                total_loss += batch_loss * batch_size
                total_samples += batch_size
                
                if batch_idx == 0:
                    print(f"   ✅ First batch - Loss: {batch_loss:.4f}, Batch size: {batch_size}")
            except Exception as e:
                print(f"   ⚠️  Error processing batch {batch_idx}: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    print(f"   Total samples processed: {total_samples}")
    
    # Calculate perplexity
    if total_samples == 0:
        score = float('nan')
    else:
        avg_loss = total_loss / total_samples
        if avg_loss <= 0 or not (torch.isfinite(torch.tensor(avg_loss))):
            score = float('nan')
        else:
            perplexity = torch.exp(torch.tensor(avg_loss))
            score = float(perplexity.item())
    
    print(f"   ✅ Evaluation complete. Score: {score:.4f}")
    
    # Calculate model hash
    model_config = model.config.to_dict()
    model_hash = calculate_hash(json.dumps(model_config, sort_keys=True).encode())
    
    return {
        "base_model": base_model_id,
        "num_training_samples": len(train_data),
        "num_epochs": num_epochs,
        "evaluation": {
            "score": score,
            "metric": metric,
            "num_samples": total_samples,
            "eval_set_hash": eval_set_hash,
            "model_weights_hash": model_hash,
        },
    }


if __name__ == "__main__":
    with app.run():
        result = run_finetune_and_eval_simple.remote()
        print("\n" + "="*70)
        print("RESULTS:")
        print("="*70)
        print(json.dumps(result, indent=2))

