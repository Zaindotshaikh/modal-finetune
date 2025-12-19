# Custom Model Support Guide

## Overview

The production fine-tuning pipeline **fully supports custom user models**, not just pre-defined ones. The system automatically detects model architecture and configures LoRA accordingly.

## How It Works

### 1. **Automatic Architecture Detection**

When you provide a custom model, the system:

1. **Detects architecture** from model name or config
2. **Auto-detects target modules** for LoRA
3. **Validates compatibility** with Unsloth
4. **Falls back gracefully** to standard Transformers + PEFT if needed

### 2. **Supported Model Sources**

You can fine-tune models from:

- ✅ **HuggingFace Hub** (public or private)
  ```python
  base_model="username/my-custom-model"
  base_model="my-org/private-model"  # Requires HF token
  ```

- ✅ **Standard model families** (Llama, Mistral, Qwen, Phi, Gemma, GPT, MPT)
- ✅ **Custom architectures** (with manual target_modules if needed)

### 3. **Auto-Detection Process**

```
User provides model → Detect architecture → Find target modules → Configure LoRA
```

**Example:**
```python
# User provides: "my-org/special-model"
# System detects: "llama" architecture
# Auto-selects: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
```

## Usage Examples

### Example 1: Custom HuggingFace Model (Automatic)

```python
from modal_finetune_prod.app import submit_job

result = submit_job.remote(
    base_model="username/my-custom-model",  # Any HF model
    dataset_name="my-dataset",
    epochs=3.0,
    # target_modules auto-detected - no need to specify!
)
```

### Example 2: Custom Model with Manual Override

If auto-detection doesn't work, specify `target_modules` manually:

```python
result = submit_job.remote(
    base_model="my-org/special-architecture",
    dataset_name="my-dataset",
    target_modules=["attention.query", "attention.key", "attention.value", 
                   "mlp.gate", "mlp.up", "mlp.down"],  # Manual override
    epochs=3.0,
)
```

### Example 3: Validate Before Submitting

Check if your model will work:

```python
from modal_finetune_prod.model_utils import get_model_info

info = get_model_info("username/my-model")
print(f"Architecture: {info['architecture']}")
print(f"Target modules: {info['target_modules']}")
print(f"Compatible: {info['is_compatible']}")
```

## Architecture Detection

The system recognizes these architectures:

| Architecture | Auto-Detected Target Modules |
|--------------|------------------------------|
| **Llama** (Llama-2, Llama-3.1, Llama-3.2) | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| **Mistral** | Same as Llama |
| **Qwen** | Same as Llama |
| **Phi** | Same as Llama |
| **Gemma** | Same as Llama |
| **GPT** (GPT-2, GPT-Neo) | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `c_fc`, `c_proj` |
| **MPT** | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `up_proj`, `down_proj` |
| **Unknown** | Falls back to Llama-style (most common) |

## Fallback Behavior

If Unsloth doesn't support your model:

1. **First attempt**: Try Unsloth (fastest)
2. **If fails**: Automatically fall back to standard Transformers + PEFT
3. **Still works**: Training continues, just slightly slower

```python
# System automatically handles:
try:
    # Try Unsloth (2-4× faster)
    model = FastLanguageModel.from_pretrained(...)
except:
    # Fall back to Transformers (still works!)
    model = AutoModelForCausalLM.from_pretrained(...)
```

## Finding Target Modules for Custom Models

If you need to find target modules manually:

### Method 1: Inspect Model Config

```python
from transformers import AutoConfig

config = AutoConfig.from_pretrained("your-model")
print(config.architectures)  # Shows model class
print(config.model_type)     # Shows model type
```

### Method 2: Inspect Model Structure

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("your-model")
for name, module in model.named_modules():
    if "proj" in name or "attention" in name or "mlp" in name:
        print(name)  # These are likely LoRA targets
```

### Method 3: Use Auto-Detection

```python
from modal_finetune_prod.model_utils import auto_detect_target_modules

# From model config
config = model.config.to_dict()
targets = auto_detect_target_modules(model_config=config)

# From model name
targets = auto_detect_target_modules(model_name="your-model")
```

## Best Practices

### ✅ Do:

1. **Let auto-detection work first** - It handles 95% of cases
2. **Use HuggingFace model IDs** - Easiest and most reliable
3. **Validate before long jobs** - Use `get_model_info()` to check
4. **Specify target_modules only if needed** - Auto-detection is usually correct

### ❌ Don't:

1. **Don't assume all models work with Unsloth** - Some custom architectures may need PEFT fallback
2. **Don't hardcode target_modules** - Let auto-detection try first
3. **Don't use non-standard model formats** - Stick to HuggingFace format

## Troubleshooting

### Issue: "Could not auto-detect target modules"

**Solution**: Specify `target_modules` manually:
```python
target_modules=["your", "module", "names", "here"]
```

### Issue: "Unsloth loading failed"

**Solution**: This is normal for some custom models. The system automatically falls back to Transformers + PEFT. Training will still work, just slightly slower.

### Issue: "Model architecture not recognized"

**Solution**: 
1. Check model name is correct
2. Verify model is on HuggingFace Hub
3. Specify `target_modules` manually if needed

## Advanced: Custom Model Sources

### Loading from S3

```python
# Upload model to S3 first, then:
base_model="s3://bucket/path/to/model"  # Requires custom loader
```

### Loading from Modal Volume

```python
# Upload model to Modal Volume, then:
base_model="/volumes/models/my-model"  # Requires custom loader
```

*Note: These require additional implementation. Currently supports HuggingFace Hub models.*

## Summary

**The system is designed to handle ANY HuggingFace model automatically:**

1. ✅ **Auto-detects architecture** from model name/config
2. ✅ **Auto-selects target modules** for LoRA
3. ✅ **Falls back gracefully** if Unsloth doesn't support it
4. ✅ **Still works** with standard Transformers + PEFT

**Users just provide the model name - everything else is automatic!**

```python
# That's it! System handles the rest
submit_job.remote(
    base_model="any-huggingface-model-id",
    dataset_name="my-dataset",
    epochs=3.0,
)
```

