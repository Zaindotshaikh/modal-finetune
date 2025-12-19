# Complete Infrastructure Setup to Match Together.ai Fine-Tuning Environment on Modal

**Goal:** Replicate Together.ai's fine-tuning infrastructure and configuration to achieve comparable or better results.

---

## 1. HARDWARE & GPU INFRASTRUCTURE

### 1.1 GPU Selection
- [ ] **GPU Type Options (Modal Pricing 2025):**
  
  | GPU Type | Cost/Hour | Cost/2 Hours | Best For | Modal Code |
  |----------|-----------|--------------|----------|------------|
  | **B200** | $6.25 | $12.50 | Largest models, fastest training | `gpu="B200"` |
  | **H200** | $4.54 | $9.08 | High performance, large models | `gpu="H200"` |
  | **H100** | $3.95 | $7.90 | High performance, balanced | `gpu="H100"` |
  | **A100 (80GB)** | $2.50 | $5.00 | **Recommended** - Balanced performance/cost | `gpu="A100"` |
  | **A100 (40GB)** | $2.10 | $4.20 | Good performance, lower cost | `gpu="A100:40GB"` |
  | **L40S** | $1.95 | $3.90 | Cost-effective for medium models | `gpu="L40S"` |
  | **A10** | $1.10 | $2.20 | Budget option, slower | `gpu="A10"` |
  | **L4** | $0.80 | $1.60 | Most affordable, small models | `gpu="L4"` |
  | **T4** | $0.59 | $1.18 | Cheapest, very slow | `gpu="T4"` |
  
  - **Recommended:** A100 (80GB) - Best balance of performance and cost
  - **For Better Performance:** H100 or H200 (faster training, but 1.5-2x more expensive)
  - **For Budget:** L40S or A10 (slower but much cheaper)
  - Together.ai typically uses A100 or H100 equivalent
  - **Note:** Better GPUs cost more but train faster (may save time = save money)

### 1.2 GPU Memory Management
- [ ] **Memory Optimization:** 
  - Use `device_map="auto"` for automatic GPU memory distribution
  - Consider gradient checkpointing for large models: `gradient_checkpointing=True`
  - Monitor GPU memory usage during training
  - **Memory Requirements by GPU:**
    - A100 (80GB): Can handle models up to ~40GB
    - A100 (40GB): Can handle models up to ~20GB
    - H100/H200: Similar to A100 but faster
    - L4/T4: Limited to small models (<10GB)

### 1.3 Multi-GPU Setup (Optional - for large models)
- [ ] **Distributed Training:**
  - If model > 40GB, use multiple GPUs: `gpu=modal.gpu.A100(count=2)`
  - Enable DDP (Distributed Data Parallel) in TrainingArguments
  - Set `ddp_find_unused_parameters=False` for efficiency

---

## 2. SOFTWARE DEPENDENCIES & VERSIONS

### 2.1 Python Environment
- [ ] **Python Version:** Python 3.11 (Together.ai standard)
  - Modal image: `modal.Image.debian_slim(python_version="3.11")`
  - **DO NOT use Python 3.14+** (Modal doesn't support it)

### 2.2 Core ML Libraries (Pin Exact Versions for Reproducibility)
- [ ] **PyTorch:** `torch==2.1.0`
  - Together.ai uses stable PyTorch versions
  - Ensure CUDA compatibility with GPU

- [ ] **Transformers:** `transformers==4.35.0`
  - Critical for model loading and training
  - Together.ai uses specific versions for stability

- [ ] **Accelerate:** `accelerate==0.24.1`
  - For efficient GPU utilization
  - Handles device_map and mixed precision

- [ ] **Datasets:** `datasets==2.14.0`
  - For data loading and preprocessing
  - Compatible with transformers

### 2.3 Fine-Tuning Libraries
- [ ] **PEFT (if using LoRA):** `peft==0.7.0`
  - For parameter-efficient fine-tuning
  - **Note:** Together.ai uses full fine-tuning by default, but supports LoRA

- [ ] **BitsAndBytes (if using quantization):** `bitsandbytes==0.41.0`
  - For 8-bit/4-bit quantization (optional)
  - Together.ai may use this for memory efficiency

### 2.4 Supporting Libraries
- [ ] **NumPy:** `numpy==1.24.3`
- [ ] **SentencePiece:** `sentencepiece==0.1.99` (for tokenizers)
- [ ] **Protobuf:** `protobuf==4.25.0`
- [ ] **PyArrow:** `pyarrow==14.0.1` (for datasets)
- [ ] **HuggingFace Hub:** `huggingface_hub>=0.16.4,<1.0.0`

### 2.5 Monitoring & Logging (Optional but Recommended)
- [ ] **Weights & Biases:** `wandb>=0.15.0`
  - Together.ai may use W&B for experiment tracking
  - Set `report_to="wandb"` in TrainingArguments

- [ ] **TensorBoard:** `tensorboard>=2.14.0`
  - Alternative to W&B
  - Set `report_to="tensorboard"`

---

## 3. MODEL LOADING & INITIALIZATION

### 3.1 Model Loading Configuration
- [ ] **Model Precision:**
  - **For Training:** `torch_dtype=torch.float32` (full precision for stability)
  - **For Inference:** `torch_dtype=torch.float16` (half precision for speed)
  - Together.ai uses float32 during training to avoid NaN issues

- [ ] **Device Mapping:**
  - Use `device_map="auto"` for automatic GPU placement
  - Ensures optimal memory distribution

- [ ] **Model Download:**
  - Cache models using HuggingFace cache
  - Use `token=hf_token` for private/gated models
  - Set `trust_remote_code=True` if model requires custom code

### 3.2 Tokenizer Configuration
- [ ] **Tokenizer Setup:**
  - Load tokenizer from same model repository
  - Set `pad_token` if None: `tokenizer.pad_token = tokenizer.eos_token`
  - Set `padding_side="right"` for causal LM
  - Verify chat template exists: `hasattr(tokenizer, "apply_chat_template")`

- [ ] **Chat Template (Critical for Messages Format):**
  - Use `tokenizer.apply_chat_template()` for messages format
  - Together.ai uses chat templates for proper formatting
  - Fallback to manual formatting if template unavailable

---

## 4. DATA PREPROCESSING & FORMATTING

### 4.1 Data Format
- [ ] **Input Format:** JSONL with `{"messages": [...]}` structure
  - Each message has `{"role": "user/assistant", "content": "..."}`
  - Together.ai expects this format for conversational fine-tuning

### 4.2 Data Loading
- [ ] **Data Source:**
  - Load from local JSONL file or inline string
  - Use Modal Volumes for large datasets (persistent storage)
  - Support both local and remote data sources

### 4.3 Tokenization Strategy
- [ ] **Chat Template Application:**
  - Apply chat template: `tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)`
  - This formats messages correctly for the model

- [ ] **Loss Masking (CRITICAL):**
  - Mask loss to compute only on assistant tokens
  - Set `labels` where user tokens = -100 (ignored in loss)
  - Together.ai does this to focus learning on assistant responses
  - Implementation:
    ```python
    # Tokenize full conversation
    full_text = tokenizer.apply_chat_template(...)
    # Tokenize only assistant part
    assistant_text = tokenizer.apply_chat_template([assistant_msg], ...)
    # Create labels with -100 for user tokens
    labels = [-100] * len(user_tokens) + assistant_token_ids
    ```

- [ ] **Sequence Length:**
  - Set `max_length=512` (or model's max context length)
  - Use `truncation=True` for longer sequences
  - Use `padding="max_length"` or dynamic padding

### 4.4 Data Collator
- [ ] **Data Collator Type:**
  - Use `DataCollatorForLanguageModeling` with `mlm=False` (causal LM)
  - Together.ai uses standard HuggingFace collators
  - Ensure labels are properly masked

---

## 5. TRAINING HYPERPARAMETERS (Match Together.ai Exactly)

### 5.1 Core Training Parameters
- [ ] **Number of Epochs:** `num_train_epochs=3`
  - Together.ai default is 3 epochs
  - Can be adjusted based on dataset size

- [ ] **Learning Rate:** `learning_rate=1e-5` (0.00001)
  - Together.ai uses 1e-5 for most models
  - Conservative learning rate for stability

- [ ] **Batch Size:** `per_device_train_batch_size=8`
  - Together.ai uses batch size 8
  - Adjust based on GPU memory (gradient accumulation if needed)

- [ ] **Gradient Accumulation:** `gradient_accumulation_steps=1`
  - Use if effective batch size needs to be larger
  - Effective batch = batch_size × gradient_accumulation_steps × num_gpus

### 5.2 Optimizer Configuration
- [ ] **Optimizer:** AdamW (default in TrainingArguments)
  - Together.ai uses AdamW optimizer
  - Beta parameters: `adam_beta1=0.9`, `adam_beta2=0.999`
  - Epsilon: `adam_epsilon=1e-8`

- [ ] **Weight Decay:** `weight_decay=0`
  - Together.ai uses 0 weight decay (no regularization)
  - Can increase to 0.01 for regularization if needed

- [ ] **Gradient Clipping:** `max_grad_norm=1.0`
  - Together.ai uses gradient clipping at 1.0
  - Prevents exploding gradients

### 5.3 Learning Rate Schedule
- [ ] **LR Scheduler:** `lr_scheduler_type="linear"`
  - Together.ai uses linear decay
  - Alternatives: "cosine", "polynomial", "constant"

- [ ] **Warmup:** `warmup_ratio=0` or `warmup_steps=0`
  - Together.ai uses no warmup (0 warmup ratio)
  - Can add warmup (0.1 = 10% of training steps) if needed

### 5.4 Precision & Numerical Stability
- [ ] **Mixed Precision:** `fp16=False`, `bf16=False`
  - Use full float32 for training stability
  - Together.ai may use bf16 on A100, but float32 is safer
  - Enable `fp16=True` only if you verify no NaN issues

- [ ] **Deterministic Training:**
  - Set random seeds: `seed=42`
  - Use `torch.backends.cudnn.deterministic=True`
  - Set `torch.use_deterministic_algorithms(True, warn_only=True)`

---

## 6. TRAINING LOOP CONFIGURATION

### 6.1 Training Arguments (Complete Configuration)
```python
TrainingArguments(
    output_dir="/tmp/finetuned_model",
    num_train_epochs=3,                    # Together.ai: 3 epochs
    per_device_train_batch_size=8,         # Together.ai: batch size 8
    learning_rate=1e-5,                    # Together.ai: 1e-5
    lr_scheduler_type="linear",            # Together.ai: linear
    warmup_ratio=0,                        # Together.ai: no warmup
    weight_decay=0,                        # Together.ai: no weight decay
    max_grad_norm=1.0,                     # Together.ai: gradient clipping
    fp16=False,                            # Use float32 for stability
    bf16=False,
    logging_steps=10,                      # Log every 10 steps
    save_strategy="epoch",                 # Save after each epoch
    save_total_limit=2,                    # Keep last 2 checkpoints
    evaluation_strategy="epoch",           # Evaluate after each epoch (if eval set)
    load_best_model_at_end=True,           # Load best checkpoint
    metric_for_best_model="loss",          # Use loss for best model selection
    greater_is_better=False,               # Lower loss is better
    seed=42,                               # Reproducibility
    report_to="wandb",                     # Optional: W&B logging
    dataloader_num_workers=4,              # Data loading workers
    remove_unused_columns=False,           # Keep all columns
)
```

### 6.2 Trainer Configuration
- [ ] **Trainer Setup:**
  - Use HuggingFace `Trainer` class
  - Pass model, training args, dataset, data collator
  - Set `model.train()` before training

- [ ] **Callbacks (Optional):**
  - `EarlyStoppingCallback` if validation set available
  - `TensorBoardCallback` for logging
  - Custom callbacks for custom metrics

---

## 7. FINE-TUNING STRATEGY

### 7.1 Full Fine-Tuning vs LoRA
- [ ] **Strategy Selection:**
  - **Together.ai Default:** Full fine-tuning (`use_lora=False`)
  - **LoRA Alternative:** Use if memory constrained
  - LoRA config if needed:
    ```python
    LoraConfig(
        r=16,                              # Rank
        lora_alpha=32,                     # Scaling factor
        lora_dropout=0.05,                 # Dropout
        target_modules=["q_proj", "v_proj"], # Target modules
        bias="none",                       # No bias
        task_type=TaskType.CAUSAL_LM,
    )
    ```

### 7.2 Model Architecture Considerations
- [ ] **Model Size:**
  - Together.ai supports various model sizes
  - Ensure GPU memory fits model + optimizer states + activations
  - Rule of thumb: Need ~3x model size in GPU memory for training

---

## 8. MONITORING & LOGGING

### 8.1 Training Metrics
- [ ] **Track Metrics:**
  - Training loss (per step/epoch)
  - Learning rate (current value)
  - Gradient norm (for debugging)
  - Perplexity (if computing during training)

### 8.2 Logging Setup
- [ ] **Logging Frequency:**
  - `logging_steps=10` (log every 10 steps)
  - `logging_first_step=True` (log first step)
  - `logging_dir="./logs"` (log directory)

### 8.3 Experiment Tracking
- [ ] **Weights & Biases:**
  - Set `WANDB_API_KEY` environment variable
  - Set `report_to="wandb"` in TrainingArguments
  - Track hyperparameters, metrics, system info

- [ ] **TensorBoard:**
  - Alternative to W&B
  - Set `report_to="tensorboard"`
  - View logs: `tensorboard --logdir ./logs`

---

## 9. CHECKPOINTING & MODEL SAVING

### 9.1 Checkpoint Strategy
- [ ] **Save Frequency:**
  - `save_strategy="epoch"` (save after each epoch)
  - Or `save_strategy="steps"` with `save_steps=500`
  - `save_total_limit=2` (keep last 2 checkpoints)

### 9.2 Model Saving
- [ ] **Save Format:**
  - Use `trainer.save_model()` or `model.save_pretrained()`
  - Save tokenizer: `tokenizer.save_pretrained()`
  - Save config: `model.config.save_pretrained()`

### 9.3 Model Upload (Optional)
- [ ] **HuggingFace Hub:**
  - Upload fine-tuned model to HF Hub
  - Use `trainer.push_to_hub()` or `model.push_to_hub()`
  - Set `push_to_hub=True` in TrainingArguments

---

## 10. MODAL-SPECIFIC CONFIGURATION

### 10.1 Modal Function Setup
- [ ] **Function Decorator:**
  ```python
  @app.function(
      image=image,                         # Docker image with dependencies
      gpu="A100",                          # GPU type (see GPU options above)
      # Options: "A100", "H100", "H200", "B200", "L40S", "A10", "L4", "T4"
      timeout=7200,                        # 2 hours timeout (adjust as needed)
      secrets=[modal.Secret.from_name("huggingface-credentials")],
      # volumes={"/data": modal.Volume.from_name("training-data")},  # Optional
  )
  ```
  
  **GPU Selection Guide:**
  - **Default (Recommended):** `gpu="A100"` - $2.50/hour, best balance
  - **Faster Training:** `gpu="H100"` - $3.95/hour, ~1.5x faster
  - **Budget Option:** `gpu="L40S"` - $1.95/hour, ~20% slower
  - **Maximum Performance:** `gpu="H200"` or `gpu="B200"` - $4.54-6.25/hour

### 10.2 Modal Image Definition
- [ ] **Docker Image:**
  - Use `modal.Image.debian_slim(python_version="3.11")`
  - Install all dependencies via `.pip_install()`
  - Set environment variables: `.env({"TOKENIZERS_PARALLELISM": "false"})`

### 10.3 Modal Secrets
- [ ] **HuggingFace Token:**
  - Create Modal secret: `modal secret create huggingface-credentials HUGGINGFACE_TOKEN=hf_...`
  - Reference in function: `secrets=[modal.Secret.from_name("huggingface-credentials")]`

### 10.4 Modal Volumes (Optional - for Large Datasets)
- [ ] **Persistent Storage:**
  - Create volume: `modal volume create training-data`
  - Mount in function: `volumes={"/data": modal.Volume.from_name("training-data")}`
  - Upload data: `modal volume put training-data /local/path /remote/path`

---

## 11. VALIDATION & EVALUATION

### 11.1 Validation Set
- [ ] **Split Strategy:**
  - Split training data: 80% train, 20% validation
  - Or use separate validation file
  - Together.ai may use validation for early stopping

### 11.2 Evaluation During Training
- [ ] **Evaluation Setup:**
  - Set `evaluation_strategy="epoch"` or `"steps"`
  - Provide `eval_dataset` to Trainer
  - Compute perplexity on validation set

### 11.3 Post-Training Evaluation
- [ ] **Final Evaluation:**
  - Evaluate on held-out test set
  - Compute perplexity, accuracy, F1 (as needed)
  - Compare with baseline model

---

## 12. ERROR HANDLING & DEBUGGING

### 12.1 NaN Detection
- [ ] **NaN Monitoring:**
  - Check for NaN loss: `if torch.isnan(loss)`
  - Check for NaN gradients
  - Reduce learning rate if NaN occurs

### 12.2 Memory Management
- [ ] **OOM Handling:**
  - Reduce batch size if OOM
  - Use gradient accumulation
  - Enable gradient checkpointing
  - Use LoRA instead of full fine-tuning

### 12.3 Debugging Tools
- [ ] **Debug Mode:**
  - Set `logging_steps=1` for verbose logging
  - Print first batch to verify data format
  - Check tokenizer output
  - Verify loss masking

---

## 13. OPTIMIZATION TIPS (Beyond Basic Setup)

### 13.1 Performance Optimizations
- [ ] **Data Loading:**
  - Set `dataloader_num_workers=4` (parallel data loading)
  - Use `pin_memory=True` for faster GPU transfer
  - Pre-process data if possible

- [ ] **Training Speed:**
  - Use `torch.compile()` if PyTorch 2.0+ (experimental)
  - Enable `torch.backends.cudnn.benchmark=True` (non-deterministic but faster)
  - Use mixed precision (bf16 on A100) if stable

### 13.2 Quality Optimizations
- [ ] **Better Convergence:**
  - Add learning rate warmup (0.1 warmup_ratio)
  - Use cosine annealing instead of linear
  - Increase training epochs if underfitting

- [ ] **Regularization:**
  - Add weight decay (0.01) if overfitting
  - Use dropout in model (if supported)
  - Data augmentation (if applicable)

---

## 14. CHECKLIST SUMMARY

### Critical (Must Have):
- [x] A100 GPU
- [x] Python 3.11
- [x] Exact library versions (torch, transformers, etc.)
- [x] Float32 precision during training
- [x] Chat template usage
- [x] Loss masking (assistant tokens only)
- [x] Hyperparameters: 3 epochs, 1e-5 LR, batch 8, linear scheduler, no warmup, grad norm 1, weight decay 0
- [x] Deterministic seeds (42)
- [x] Proper tokenizer configuration

### Important (Should Have):
- [ ] Weights & Biases logging
- [ ] Validation set evaluation
- [ ] Checkpoint saving
- [ ] Error handling (NaN detection)
- [ ] Modal secrets for HF token

### Optional (Nice to Have):
- [ ] Multi-GPU support
- [ ] Modal Volumes for large datasets
- [ ] Model upload to HF Hub
- [ ] Early stopping
- [ ] Advanced optimizations

---

## 15. VERIFICATION STEPS

### 15.1 Pre-Training Verification
- [ ] Verify model loads correctly
- [ ] Verify tokenizer works with chat template
- [ ] Verify data loads and formats correctly
- [ ] Verify loss masking is correct (check labels)
- [ ] Verify GPU memory is sufficient

### 15.2 During Training Verification
- [ ] Monitor loss decreases (not NaN)
- [ ] Monitor GPU utilization (should be >80%)
- [ ] Monitor learning rate schedule
- [ ] Check checkpoint saves correctly

### 15.3 Post-Training Verification
- [ ] Verify model saves correctly
- [ ] Verify evaluation runs correctly
- [ ] Compare results with Together.ai baseline
- [ ] Check perplexity improvement

---

## 16. COMMON PITFALLS TO AVOID

1. **❌ Using FP16/BF16 without testing** → Can cause NaN loss
2. **❌ Not using chat templates** → Wrong input format
3. **❌ Not masking loss** → Training on wrong tokens
4. **❌ Wrong hyperparameters** → Poor results
5. **❌ Insufficient GPU memory** → OOM errors
6. **❌ Non-deterministic training** → Unreproducible results
7. **❌ Wrong tokenizer padding** → Incorrect sequences
8. **❌ Not handling None pad_token** → Tokenization errors

---

## 18. COST ESTIMATION & BUDGET PLANNING

### 18.1 Cost Calculation
- [ ] **Typical Fine-Tuning Duration:**
  - Small models (1-3B params): 30-60 minutes
  - Medium models (7-13B params): 1-3 hours
  - Large models (30B+ params): 3-8 hours

### 18.2 $20 Credit Sufficiency Analysis

**With A100 (80GB) - $2.50/hour:**
- $20 ÷ $2.50/hour = **8 hours of GPU time**
- **Can run:** ~8-16 small model fine-tunings OR 2-4 medium model fine-tunings OR 1-2 large model fine-tunings
- **Verdict:** ✅ **YES, $20 is sufficient** for most fine-tuning tasks (1-3 runs)

**With H100 - $3.95/hour:**
- $20 ÷ $3.95/hour = **5 hours of GPU time**
- **Can run:** ~5-10 small model fine-tunings OR 1-2 medium model fine-tunings OR 1 large model fine-tuning
- **Verdict:** ✅ **YES, $20 is sufficient** for 1-2 fine-tuning runs

**With L40S (Budget) - $1.95/hour:**
- $20 ÷ $1.95/hour = **10.25 hours of GPU time**
- **Can run:** ~10-20 small model fine-tunings OR 3-5 medium model fine-tunings
- **Verdict:** ✅ **YES, $20 is more than sufficient** for multiple runs

**With T4 (Cheapest) - $0.59/hour:**
- $20 ÷ $0.59/hour = **33.9 hours of GPU time**
- **Can run:** Many fine-tunings, but very slow (may not be practical)
- **Verdict:** ⚠️ **Possible but not recommended** (too slow for production)

### 18.3 Cost Optimization Tips
- [ ] **Use A100 (80GB) for balance** - Best performance/cost ratio
- [ ] **Monitor training time** - Stop early if loss plateaus
- [ ] **Use gradient checkpointing** - Reduces memory, may allow smaller GPU
- [ ] **Optimize batch size** - Larger batches = fewer steps = less time
- [ ] **Use evaluation during training** - Stop early if validation doesn't improve

### 18.4 Modal Free Credits
- [ ] **Starter Plan:** $30 free credits per month
- [ ] **Trial Credits:** May have additional trial credits
- [ ] **Check Modal Dashboard:** Monitor usage and remaining credits

### 18.5 Cost Breakdown Example (A100)
**Single Fine-Tuning Run:**
- Model loading: ~5 minutes = $0.21
- Training (1 hour): $2.50
- Evaluation: ~10 minutes = $0.42
- **Total per run: ~$3.13**

**With $20 credit:**
- Can run **~6 complete fine-tuning + evaluation cycles**
- Or **~8 hours of pure training time**

---

## 17. EXPECTED RESULTS

### Success Criteria:
- ✅ Training loss decreases smoothly (no NaN)
- ✅ Validation perplexity improves
- ✅ Test perplexity is lower than baseline
- ✅ Model generates coherent responses
- ✅ Results are reproducible (same seed = same results)

### Comparison with Together.ai:
- Perplexity should be within 5-10% of Together.ai results
- If significantly worse, check:
  - Hyperparameters match exactly
  - Loss masking is correct
  - Chat template is used
  - Data format is identical

---

**Last Updated:** 2025-01-27  
**Based on:** Together.ai fine-tuning documentation and Modal pipeline analysis

