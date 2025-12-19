# Available Base Models for Fine-Tuning

## Quick Reference

| Model | Size | Speed | Quality | Cost | Best For |
|-------|------|-------|---------|------|----------|
| **TinyLlama** | 1.1B | ⚡⚡⚡ Fast | ⭐ Basic | $0.50-1 | Quick testing |
| **Llama 3.2 3B** | 3B | ⚡⚡ Fast | ⭐⭐ Good | $1-2 | **Recommended** |
| **Llama 3.1 8B** | 8B | ⚡ Medium | ⭐⭐⭐ Excellent | $4-8 | Production |
| **Mistral 7B** | 7B | ⚡ Medium | ⭐⭐⭐ Excellent | $4-8 | Instructions |
| **Qwen2 7B** | 7B | ⚡ Medium | ⭐⭐⭐ Excellent | $4-8 | Multilingual |

## Model Details

### 1. TinyLlama 1.1B (Fastest)
- **Model ID**: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- **Size**: 1.1 billion parameters
- **Training Time**: 30-60 minutes
- **Cost**: $0.50-$1.00
- **Best For**: Quick testing, learning, prototyping
- **Limitations**: Lower quality, limited context understanding

### 2. Llama 3.2 3B (Recommended)
- **Model ID**: `unsloth/llama-3.2-3b-bnb-4bit`
- **Size**: 3 billion parameters
- **Training Time**: 1-2 hours
- **Cost**: $1-2
- **Best For**: **Best balance of speed, cost, and quality**
- **Advantages**: Good performance, fast training, affordable

### 3. Llama 3.1 8B (High Quality)
- **Model ID**: `unsloth/llama-3.1-8b-bnb-4bit`
- **Size**: 8 billion parameters
- **Training Time**: 2-4 hours
- **Cost**: $4-8
- **Best For**: Production use, high-quality outputs
- **Advantages**: Excellent performance, strong reasoning

### 4. Mistral 7B (Instruction Following)
- **Model ID**: `unsloth/Mistral-7B-Instruct-v0.3-bnb-4bit`
- **Size**: 7 billion parameters
- **Training Time**: 2-4 hours
- **Cost**: $4-8
- **Best For**: Instruction-following tasks, chat applications
- **Advantages**: Great at following instructions, conversational

### 5. Qwen2 7B (Multilingual)
- **Model ID**: `unsloth/Qwen2-7B-Instruct-bnb-4bit`
- **Size**: 7 billion parameters
- **Training Time**: 2-4 hours
- **Cost**: $4-8
- **Best For**: Multilingual tasks, international applications
- **Advantages**: Strong multilingual support, good performance

## How to Change Models

### Option 1: Edit the Script
In `test_finetune_simple.py`, change this line:
```python
SELECTED_MODEL = "llama3.2-3b"  # Change to any model from MODEL_OPTIONS
```

### Option 2: Use Different Scripts
- `test_finetune_simple.py` - For small/medium models (TinyLlama, Llama 3.2)
- `test_finetune_large_model.py` - For large models (Mistral, Llama 3.1)

### Option 3: Custom Model
You can use any HuggingFace model by directly specifying:
```python
"base_model": "your-username/your-model-name"
```

## Recommendations

### For Testing/Development:
- **Start with**: Llama 3.2 3B (best balance)
- **Quick tests**: TinyLlama 1.1B

### For Production:
- **Best quality**: Llama 3.1 8B or Mistral 7B
- **Multilingual**: Qwen2 7B
- **Budget-friendly**: Llama 3.2 3B

### For Specific Tasks:
- **Chat/Conversation**: Mistral 7B
- **Multilingual**: Qwen2 7B
- **General purpose**: Llama 3.1 8B
- **Quick iterations**: Llama 3.2 3B

## Model Configuration

Each model has optimized settings:
- **Batch size**: Adjusted for model size
- **LoRA rank**: Higher for larger models
- **Sequence length**: Longer for better models
- **Learning rate**: Optimized per model

All models use 4-bit quantization (QLoRA) for memory efficiency.

