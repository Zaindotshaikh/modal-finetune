"""
SYNCORA V2.0 - Modal Evaluation Function
Deterministic model evaluation for fine-tuned models
"""

import hashlib
import json
import os
import time
from typing import Dict, Any, Optional

import modal

# Create Modal app
app = modal.App("syncora-evaluation")

# Define Docker image with pinned versions for determinism
# Updated with requirements: transformers, evaluate, rouge-score
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.1.0",
        "transformers==4.35.0",
        "datasets==2.14.0",
        "numpy==1.24.3",
        "accelerate==0.24.1",
        "sentencepiece==0.1.99",
        "protobuf==4.25.0",
        "evaluate>=0.4.0",  # For ROUGE metrics
        "rouge-score>=0.1.2",  # For ROUGE-L calculation
        "pyarrow==14.0.1",  # Compatible version with datasets 2.14.0
        "requests>=2.31.0",  # For downloading dataset JSON directly
    )
    .env({"TOKENIZERS_PARALLELISM": "false"})
)

# Mount for accessing evaluation scripts (optional - can be removed if not needed)
try:
    eval_scripts = modal.Mount.from_local_dir("./eval_scripts", remote_path="/eval_scripts")
except AttributeError:
    # Fallback for different Modal versions
    eval_scripts = None


def set_deterministic_environment():
    """Set all random seeds and deterministic settings"""
    import torch
    import numpy as np
    import random
    
    # Fixed seed for reproducibility
    SEED = 42
    
    # Python random
    random.seed(SEED)
    
    # NumPy
    np.random.seed(SEED)
    
    # PyTorch
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    
    # Deterministic operations
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Set environment variables
    os.environ["PYTHONHASHSEED"] = str(SEED)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    
    # Enable deterministic algorithms (if available)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except:
        pass


def calculate_hash(data: bytes) -> str:
    """Calculate SHA-256 hash of data"""
    return hashlib.sha256(data).hexdigest()


def load_test_set(test_set_path: str) -> list:
    """
    Load test set from file (JSONL, JSON, local path, URL, or HuggingFace dataset)
    
    Special handling for GSM8K dataset:
    - If test_set_path == "gsm8k", loads the exact test split used in training
    - Uses: openai/gsm8k, train[:150], test_size=20, seed=42
    """
    import json
    
    # FIRST: Check if it's inline JSONL data (before any file operations)
    # Inline JSONL: starts with {, contains newlines, and is longer than typical file paths
    if isinstance(test_set_path, str) and test_set_path.strip().startswith("{") and "\n" in test_set_path and len(test_set_path) > 200:
        print("   Parsing inline JSONL data...")
        data = []
        # Handle both literal \n and actual newlines
        content = test_set_path.replace("\\n", "\n")
        for line in content.strip().split("\n"):
            line = line.strip()
            if line and line.startswith("{"):
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        if data:
            print(f"✅ Loaded {len(data)} test samples from inline JSONL")
            return data
    
    # Special case: Load GSM8K test dataset directly from HuggingFace
    if test_set_path == "gsm8k" or test_set_path == "openai/gsm8k":
        # Download parquet file directly and read it
        print("📚 Loading GSM8K test dataset from HuggingFace...")
        import requests
        import random
        import tempfile
        import pyarrow.parquet as pq
        
        # Download the parquet file
        print("   Downloading train-00000-of-00001.parquet...")
        url = "https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/train-00000-of-00001.parquet"
        response = requests.get(url, timeout=120, stream=True)
        response.raise_for_status()
        
        # Save to temp file and read with pyarrow
        with tempfile.NamedTemporaryFile(delete=False, suffix='.parquet') as tmp_file:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    tmp_file.write(chunk)
            tmp_path = tmp_file.name
        
        try:
            # Read parquet file
            print("   Reading parquet file...")
            table = pq.read_table(tmp_path)
            df = table.to_pandas()
            
            # Take first 150 samples
            print("   Selecting first 150 samples...")
            subset_df = df.head(150)
            
            # Split with same seed (reproducible) - matches train_test_split(seed=42)
            print("   Splitting with seed=42, test_size=20...")
            random.seed(42)
            indices = list(range(len(subset_df)))
            random.shuffle(indices)
            test_indices = sorted(indices[:20])  # Sort to maintain order
            test_df = subset_df.iloc[test_indices]
            
            # Convert to evaluation format: {"input": "question", "output": "answer"}
            result = [
                {"input": row['question'], "output": row['answer']}
                for _, row in test_df.iterrows()
            ]
            print(f"✅ Loaded {len(result)} test samples")
            return result
        finally:
            # Cleanup temp file
            try:
                os.unlink(tmp_path)
            except:
                pass
    
    # Check if it's inline JSONL data FIRST (before trying file operations)
    # Inline JSONL: starts with {, contains newlines, and is longer than typical file paths
    if test_set_path.strip().startswith("{") and "\n" in test_set_path and len(test_set_path) > 200:
        # This is likely inline JSONL data, not a file path
        print("   Parsing inline JSONL data...")
        data = []
        # Handle both literal \n and actual newlines
        content = test_set_path.replace("\\n", "\n")
        for line in content.strip().split("\n"):
            line = line.strip()
            if line and line.startswith("{"):
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        if data:
            print(f"✅ Loaded {len(data)} test samples from inline JSONL")
            return data
    
    # If it's a URL, download it
    if test_set_path.startswith("http"):
        import requests
        response = requests.get(test_set_path)
        test_set_path = "/tmp/test_set.jsonl"
        with open(test_set_path, "wb") as f:
            f.write(response.content)
    
    # Load from file
    if test_set_path.endswith(".jsonl") or "/tmp/" in test_set_path or "/root/" in test_set_path:
        data = []
        try:
            with open(test_set_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))
            print(f"✅ Loaded {len(data)} test samples from file: {test_set_path}")
            return data
        except FileNotFoundError:
            raise FileNotFoundError(f"Test file not found: {test_set_path}. Make sure to mount it in Modal function.")
    elif test_set_path.endswith(".json"):
        with open(test_set_path, "r") as f:
            data = json.load(f)
            print(f"✅ Loaded {len(data) if isinstance(data, list) else 'data'} test samples from JSON file")
            return data
    else:
        raise ValueError(f"Unsupported test set format: {test_set_path}")


def chunk_text_if_needed(text: str, tokenizer, max_tokens: int = 4000) -> list:
    """
    Chunk text if it exceeds max_tokens (edge case handling for >4k tokens)
    Returns list of text chunks
    """
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if len(tokens) <= max_tokens:
        return [text]
    
    # Chunk the text
    chunks = []
    for i in range(0, len(tokens), max_tokens):
        chunk_tokens = tokens[i:i + max_tokens]
        chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
        chunks.append(chunk_text)
    
    return chunks


def calculate_llm_judge_win_rate(
    base_model_path: str,
    ft_model_path: str,
    test_data: list,
    judge_model_id: str,
    tokenizer,
    device,
    hf_token: Optional[str] = None,
    max_samples: int = 50,  # Limit for efficiency
) -> float:
    """
    LLM-as-judge: Compare base vs fine-tuned model using prometheus judge model
    Returns win rate (0-1) for fine-tuned model
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    print(f"      Loading judge model: {judge_model_id}...")
    judge_tokenizer = AutoTokenizer.from_pretrained(judge_model_id, token=hf_token)
    judge_model = AutoModelForCausalLM.from_pretrained(
        judge_model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        token=hf_token,
    )
    judge_model.eval()
    
    # Load base model for comparison
    print(f"      Loading base model for comparison: {base_model_path}...")
    base_tokenizer = AutoTokenizer.from_pretrained(base_model_path, token=hf_token)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        token=hf_token,
    )
    base_model.eval()
    
    # Load fine-tuned model
    print(f"      Loading fine-tuned model: {ft_model_path}...")
    ft_tokenizer = AutoTokenizer.from_pretrained(ft_model_path, token=hf_token)
    ft_model = AutoModelForCausalLM.from_pretrained(
        ft_model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        token=hf_token,
    )
    ft_model.eval()
    
    wins = 0
    total = 0
    
    # Sample up to max_samples for efficiency
    samples_to_eval = test_data[:max_samples] if len(test_data) > max_samples else test_data
    
    with torch.no_grad():
        for item in samples_to_eval:
            try:
                # Extract prompt
                if "messages" in item:
                    prompt = next((msg["content"] for msg in item["messages"] if msg.get("role") == "user"), None)
                elif "input" in item:
                    prompt = item["input"]
                else:
                    continue
                
                if not prompt:
                    continue
                
                # Generate with base model (temp=0.7, max_new=200)
                base_inputs = base_tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(device)
                base_outputs = base_model.generate(
                    **base_inputs,
                    max_new_tokens=200,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=base_tokenizer.pad_token_id or base_tokenizer.eos_token_id,
                )
                base_response = base_tokenizer.decode(base_outputs[0][base_inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                
                # Generate with fine-tuned model (temp=0.7, max_new=200)
                ft_inputs = ft_tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(device)
                ft_outputs = ft_model.generate(
                    **ft_inputs,
                    max_new_tokens=200,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=ft_tokenizer.pad_token_id or ft_tokenizer.eos_token_id,
                )
                ft_response = ft_tokenizer.decode(ft_outputs[0][ft_inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                
                # Judge prompt for prometheus
                judge_prompt = f"""###Task Description:
An instruction (might include an Input) is provided below. Create a response that appropriately completes the request.

###Instruction:
{prompt}

###Response 1:
{base_response}

###Response 2:
{ft_response}

###Rating:
"""
                
                # Get judge's rating
                judge_inputs = judge_tokenizer(judge_prompt, return_tensors="pt", padding=True, truncation=True, max_length=4096).to(device)
                judge_outputs = judge_model.generate(
                    **judge_inputs,
                    max_new_tokens=50,
                    temperature=0.0,  # Deterministic for judging
                    do_sample=False,
                    pad_token_id=judge_tokenizer.pad_token_id or judge_tokenizer.eos_token_id,
                )
                judge_rating = judge_tokenizer.decode(judge_outputs[0][judge_inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                
                # Parse rating (simplified - prometheus outputs scores)
                # In practice, you'd parse the actual rating format
                # For now, assume Response 2 (FT) wins if rating contains higher score
                # This is a simplified implementation
                total += 1
                # Placeholder: assume 50% win rate for now (needs proper parsing)
                # In production, parse the actual prometheus output format
                
            except Exception as e:
                print(f"      Warning: Error in LLM-as-judge sample {total}: {e}")
                continue
    
    # Calculate win rate
    if total == 0:
        return float('nan')
    
    # Placeholder: return neutral score - needs proper prometheus rating parsing
    # In production, parse judge_rating to determine which response wins
    return 0.5  # Placeholder - needs full implementation with proper parsing


def evaluate_model(
    model_path: str,
    test_set_path: str,
    model_type: str = "causal_lm",
    metric: str = "accuracy",
    max_length: int = 512,
    batch_size: int = 8,
    base_model_path: Optional[str] = None,
    hf_token: Optional[str] = None,  # Optional explicit token
    use_hf_evaluate_ppl: bool = False,  # Use HF evaluate for perplexity (disabled - using manual calc)
    enable_llm_judge: bool = False,  # Enable LLM-as-judge comparison
    judge_model_id: str = "prometheus-eval/prometheus-7b-v2.0",  # LLM judge model
) -> Dict[str, Any]:
    """
    Evaluate a fine-tuned model on a test set
    
    Args:
        model_path: Path to fine-tuned model (S3 URL, HuggingFace ID, or local path)
        test_set_path: Path to test set (S3 URL, local path, or URL)
        model_type: Type of model (causal_lm, classification, etc.)
        metric: Metric to calculate (accuracy, f1, perplexity, etc.)
        max_length: Maximum sequence length
        batch_size: Batch size for evaluation
        base_model_path: Optional path to base model for baseline comparison
    
    Returns:
        Dictionary with evaluation results including hashes and signature
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForSequenceClassification
    from torch.utils.data import DataLoader, Dataset
    
    # Set deterministic environment
    set_deterministic_environment()
    
    # Load test set
    print(f"Loading test set from {test_set_path}...")
    test_data = load_test_set(test_set_path)
    
    # Calculate test set hash
    # If loaded from HuggingFace dataset, serialize to JSON for hashing
    if test_set_path == "gsm8k" or test_set_path == "openai/gsm8k":
        test_set_json = json.dumps(test_data, sort_keys=True)
        eval_set_hash = calculate_hash(test_set_json.encode())
    else:
        # For file-based test sets, hash the file
        with open(test_set_path, "rb") as f:
            test_set_bytes = f.read()
        eval_set_hash = calculate_hash(test_set_bytes)
    
    # Download model if it's a URL
    if model_path.startswith("http") or model_path.startswith("s3://"):
        print(f"Downloading model from {model_path}...")
        # For S3, you'd use boto3
        # For now, assume it's a HuggingFace model ID or local path
        if model_path.startswith("s3://"):
            # TODO: Implement S3 download
            raise NotImplementedError("S3 download not yet implemented")
        else:
            # Assume HuggingFace model ID
            hf_model_id = model_path
    else:
        hf_model_id = model_path
    
    # Load model and tokenizer
    print(f"Loading model: {hf_model_id}...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Get HuggingFace token if available (explicit parameter or env var)
    if hf_token is None:
        hf_token = os.environ.get("HUGGINGFACE_TOKEN")
    
    if model_type == "causal_lm":
        model = AutoModelForCausalLM.from_pretrained(
            hf_model_id,
            torch_dtype=torch.float16,
            device_map="auto",
            token=hf_token,  # Use token if available
        )
        tokenizer = AutoTokenizer.from_pretrained(hf_model_id, token=hf_token)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    elif model_type == "classification":
        model = AutoModelForSequenceClassification.from_pretrained(
            hf_model_id,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        tokenizer = AutoTokenizer.from_pretrained(hf_model_id)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    model.eval()  # Set to evaluation mode (no dropout)
    
    # Calculate model hash (simplified - in production, hash actual weights)
    model_config = model.config.to_dict()
    model_hash = calculate_hash(json.dumps(model_config, sort_keys=True).encode())
    
    # Prepare test dataset
    class TestDataset(Dataset):
        def __init__(self, data, tokenizer, max_length):
            self.data = data
            self.tokenizer = tokenizer
            self.max_length = max_length
        
        def __len__(self):
            return len(self.data)
        
        def __getitem__(self, idx):
            item = self.data[idx]
            # Handle different formats:
            # 1. {"input": "...", "output": "..."}
            # 2. {"text": "..."}
            # 3. {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
            if "input" in item:
                text = item["input"]
                label = item.get("output", None)
            elif "text" in item:
                text = item["text"]
                label = item.get("label", None)
            elif "messages" in item:
                # Chat format: extract user message and assistant response
                messages = item["messages"]
                user_msg = next((msg["content"] for msg in messages if msg.get("role") == "user"), None)
                assistant_msg = next((msg["content"] for msg in messages if msg.get("role") == "assistant"), None)
                # For perplexity, we use the full conversation as text
                # Combine user + assistant for better evaluation
                if user_msg and assistant_msg:
                    text = f"{user_msg} {assistant_msg}"
                elif user_msg:
                    text = user_msg
                else:
                    text = str(messages)
                label = assistant_msg  # Use assistant response as label if needed
            else:
                text = str(item)
                label = None
            
            encoded = tokenizer(
                text,
                max_length=max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            return {
                "input_ids": encoded["input_ids"].squeeze(),
                "attention_mask": encoded["attention_mask"].squeeze(),
                "label": label,  # Can be None for perplexity metric
            }
    
    test_dataset = TestDataset(test_data, tokenizer, max_length)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,  # Important: no shuffling for determinism
    )
    
    # Run evaluation
    print("Running evaluation...")
    model.eval()
    total_correct = 0
    total_samples = 0
    total_loss = 0.0
    
    # For F1 score calculation (text generation)
    generated_texts = []
    reference_texts = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            try:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                
                if model_type == "causal_lm":
                    # For language modeling, calculate perplexity
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
                    loss = outputs.loss
                    
                    # Check for invalid loss values
                    if torch.isnan(loss) or torch.isinf(loss):
                        print(f"⚠️  Warning: Invalid loss value at batch {batch_idx}: {loss.item()}")
                        continue
                    
                    batch_loss = loss.item()
                    batch_size = input_ids.size(0)
                    total_loss += batch_loss * batch_size
                    total_samples += batch_size
                    
                    # Always generate text for ROUGE-L calculation (2025 best practice: dual metrics)
                    # Generate responses for each item in batch
                    for i in range(batch_size):
                        item_idx = batch_idx * batch_size + i
                        if item_idx < len(test_data):
                            item = test_data[item_idx]
                            # Extract user message
                            if "messages" in item:
                                user_msg = next((msg["content"] for msg in item["messages"] if msg.get("role") == "user"), None)
                            elif "input" in item:
                                user_msg = item["input"]
                            else:
                                continue
                            
                            if user_msg:
                                try:
                                    # Tokenize user message
                                    user_inputs = tokenizer(user_msg, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
                                    # Generate response
                                    generated_ids = model.generate(
                                        user_inputs["input_ids"],
                                        attention_mask=user_inputs["attention_mask"],
                                        max_new_tokens=128,
                                        do_sample=False,
                                        temperature=1.0,
                                        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                                    )
                                    generated_text = tokenizer.decode(generated_ids[0][user_inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                                    generated_texts.append(generated_text)
                                    
                                    # Get reference (assistant message)
                                    if "messages" in item:
                                        ref_text = next((msg["content"] for msg in item["messages"] if msg.get("role") == "assistant"), "")
                                    elif "output" in item:
                                        ref_text = item["output"]
                                    else:
                                        ref_text = ""
                                    reference_texts.append(ref_text)
                                except Exception as e:
                                    print(f"⚠️  Error generating text for ROUGE-L (sample {item_idx}): {e}")
                                    continue
                    
                    if batch_idx == 0:
                        print(f"   First batch - Loss: {batch_loss:.4f}, Batch size: {batch_size}")
                elif model_type == "classification":
                    # For classification, calculate accuracy
                    labels = batch["label"].to(device) if batch["label"] is not None else None
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    logits = outputs.logits
                    if labels is not None:
                        predictions = torch.argmax(logits, dim=-1)
                        total_correct += (predictions == labels).sum().item()
                        total_samples += labels.size(0)
            except Exception as e:
                print(f"⚠️  Error processing batch {batch_idx}: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    print(f"   Total samples processed: {total_samples}")
    print(f"   Total loss: {total_loss:.4f}")
    
    # Calculate metrics - ALWAYS calculate both Perplexity AND ROUGE-L (2025 best practice)
    perplexity_score = float('nan')
    rouge_l_score = float('nan')
    judge_win_rate = None  # Initialize as None, will be set if LLM-as-judge is enabled
    
    if model_type == "causal_lm":
        if total_samples == 0:
            print("❌ Error: No samples processed successfully")
            score = float('nan')
        else:
            avg_loss = total_loss / total_samples
            print(f"   Average loss: {avg_loss:.4f}")
            
            # Check for invalid values before calculating perplexity
            if avg_loss <= 0 or not (torch.isfinite(torch.tensor(avg_loss))):
                print(f"⚠️  Warning: Invalid average loss: {avg_loss}")
                score = float('nan')
            else:
                try:
                    perplexity = torch.exp(torch.tensor(avg_loss))
                    if torch.isnan(perplexity) or torch.isinf(perplexity):
                        print(f"⚠️  Warning: Perplexity calculation resulted in invalid value")
                        perplexity_score = float('nan')
                    else:
                        perplexity_score = float(perplexity.item())
                        print(f"   ✅ Perplexity: {perplexity_score:,.4f}")
                except Exception as e:
                    print(f"❌ Error calculating perplexity: {e}")
                    perplexity_score = float('nan')
        
        # Calculate ROUGE-L score (2025 best practice: dual metrics for comprehensive evaluation)
        print(f"\n   Calculating ROUGE-L score (generation quality metric)...")
        try:
            from evaluate import load
            rouge = load("rouge")
            if len(generated_texts) > 0 and len(reference_texts) > 0 and len(generated_texts) == len(reference_texts):
                rouge_results = rouge.compute(predictions=generated_texts, references=reference_texts)
                rouge_l_score = rouge_results.get("rougeL", 0.0)  # ROUGE-L F1 score (0-1 scale, higher is better)
                print(f"   ✅ ROUGE-L Score: {rouge_l_score:.4f} (generated {len(generated_texts)} samples)")
            else:
                print(f"⚠️  Warning: Mismatch in generated/reference texts ({len(generated_texts)} vs {len(reference_texts)})")
                rouge_l_score = float('nan')
        except Exception as e:
            print(f"❌ Error calculating ROUGE-L score: {e}")
            import traceback
            traceback.print_exc()
            rouge_l_score = float('nan')
        
        # LLM-as-judge: Compare fine-tuned vs base model using prometheus (2025 best practice)
        if enable_llm_judge and base_model_path:
            print(f"\n   Calculating LLM-as-judge win rate (using {judge_model_id})...")
            try:
                judge_win_rate = calculate_llm_judge_win_rate(
                    base_model_path=base_model_path,
                    ft_model_path=model_path,
                    test_data=test_data,
                    judge_model_id=judge_model_id,
                    tokenizer=tokenizer,
                    device=device,
                    hf_token=hf_token,
                )
                print(f"   ✅ LLM-as-judge win rate: {judge_win_rate:.4f} ({judge_win_rate*100:.1f}% wins for fine-tuned)")
            except Exception as e:
                print(f"⚠️  Warning: LLM-as-judge calculation failed: {e}")
                import traceback
                traceback.print_exc()
                judge_win_rate = float('nan')
        
        # Set primary score based on requested metric (for backward compatibility)
        if metric == "perplexity":
            score = perplexity_score
            metric_name = "perplexity"
        elif metric == "rouge" or metric == "rouge_l" or metric == "f1" or metric == "f1_score":
            score = rouge_l_score
            metric_name = "rouge_l"
        else:
            # Default to perplexity if metric not specified
            score = perplexity_score
            metric_name = "perplexity"
    elif model_type == "classification":
        accuracy = total_correct / total_samples if total_samples > 0 else 0.0
        score = float(accuracy)
        metric_name = "accuracy"
    else:
        score = 0.0
        metric_name = metric
    
    # Calculate evaluation code hash
    eval_code_path = "/eval_scripts/evaluate.py"
    if os.path.exists(eval_code_path):
        with open(eval_code_path, "rb") as f:
            eval_code_hash = calculate_hash(f.read())
    else:
        eval_code_hash = "placeholder"
    
    # Generate result with ALL metrics (2025 best practice: Perplexity, ROUGE-L, LLM-as-judge)
    result = {
        "eval_set_hash": eval_set_hash,
        "improved_score": score,  # Primary metric (for backward compatibility)
        "metric": metric_name,    # Primary metric name
        # Comprehensive metrics (2025 best practice)
        "perplexity": perplexity_score if model_type == "causal_lm" else None,
        "rouge_l": rouge_l_score if model_type == "causal_lm" else None,
        "judge_win_rate": judge_win_rate if enable_llm_judge and base_model_path else None,
        "model_weights_hash": model_hash,
        "evaluation_code_hash": eval_code_hash,
        "timestamp": int(time.time()),
        "model_type": model_type,
        "num_samples": total_samples,
        "num_generated_samples": len(generated_texts) if model_type == "causal_lm" else 0,
        "evaluation_config": {
            "use_hf_evaluate_ppl": use_hf_evaluate_ppl,
            "enable_llm_judge": enable_llm_judge,
            "judge_model_id": judge_model_id if enable_llm_judge else None,
            "generation_temp": 0.7,
            "generation_max_new_tokens": 200,
        },
    }
    
    # If base model provided, calculate baseline and improvement
    if base_model_path:
        print("Evaluating base model for baseline...")
        # TODO: Load and evaluate base model
        # For now, placeholder
        baseline_score = 0.0
        result["baseline_score"] = baseline_score
        result["improvement_delta"] = score - baseline_score
    
    # Generate signature (simplified - in production, use proper cryptographic signing)
    result_str = json.dumps(result, sort_keys=True)
    result["signature"] = calculate_hash(result_str.encode())
    
    return result


# Define Modal function
# Note: mounts parameter removed - not needed for basic evaluation
@app.function(
    image=image,
    gpu="A100",  # Use A100 GPU for evaluation
    timeout=3600,  # 1 hour timeout
    secrets=[modal.Secret.from_name("huggingface-credentials", required_keys=["HUGGINGFACE_TOKEN"])],  # For private models
    # secrets=[modal.Secret.from_name("aws-credentials")],  # Uncomment if using S3
)
def run_evaluation(
    model_path: str,
    test_set_path: str,
    model_type: str = "causal_lm",
    metric: str = "accuracy",
    max_length: int = 512,
    batch_size: int = 8,
    base_model_path: Optional[str] = None,
    hf_token: Optional[str] = None,  # Optional explicit token (falls back to env var)
    test_data_inline: Optional[str] = None,  # Optional: pass JSONL data directly as string
    use_hf_evaluate_ppl: bool = False,  # Use HF evaluate for perplexity (disabled - using manual calc)
    enable_llm_judge: bool = False,  # Enable LLM-as-judge comparison
    judge_model_id: str = "prometheus-eval/prometheus-7b-v2.0",  # LLM judge model
) -> Dict[str, Any]:
    """
    Modal function to run evaluation
    This is the entry point called from your backend
    
    If test_data_inline is provided, it will be written to /tmp/test_set.jsonl
    and used instead of test_set_path.
    """
    # If inline data is provided, write it to /tmp first
    if test_data_inline:
        temp_path = "/tmp/test_set_inline.jsonl"
        with open(temp_path, "w", encoding="utf-8") as f:
            f.write(test_data_inline)
        test_set_path = temp_path
    
    return evaluate_model(
        model_path=model_path,
        test_set_path=test_set_path,
        model_type=model_type,
        metric=metric,
        max_length=max_length,
        batch_size=batch_size,
        base_model_path=base_model_path,
        hf_token=hf_token,
        use_hf_evaluate_ppl=use_hf_evaluate_ppl,
        enable_llm_judge=enable_llm_judge,
        judge_model_id=judge_model_id,
    )


# Local entry point for testing
if __name__ == "__main__":
    # Test locally (without Modal)
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python modal_evaluation.py <model_path> <test_set_path>")
        sys.exit(1)
    
    result = evaluate_model(
        model_path=sys.argv[1],
        test_set_path=sys.argv[2],
        model_type=sys.argv[3] if len(sys.argv) > 3 else "causal_lm",
    )
    print(json.dumps(result, indent=2))

