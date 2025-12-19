# Evaluation Metrics Guide

## Overview

The fine-tuning pipeline now supports comprehensive evaluation metrics including:
- **Language Model Metrics**: Perplexity, Eval Loss
- **Classification Metrics**: Accuracy, Precision, Recall, F1 (macro & weighted)
- **Regression Metrics**: MSE, RMSE, MAE, R²

## Metrics Details

### 1. Language Model Metrics (Always Calculated)

#### Perplexity
- **What it measures**: How "surprised" the model is when predicting the next token
- **Lower is better**: Lower perplexity = better model performance
- **Formula**: `exp(eval_loss)`

#### Eval Loss
- **What it measures**: Cross-entropy loss on evaluation dataset
- **Lower is better**: Lower loss = better model performance

### 2. Classification Metrics (Auto-detected)

Automatically calculated when dataset has `label` or `output` fields with class labels.

#### Accuracy
- **What it measures**: Percentage of correct predictions
- **Range**: 0.0 to 1.0 (higher is better)
- **Formula**: `correct_predictions / total_predictions`

#### Precision (Macro & Weighted)
- **What it measures**: Of all positive predictions, how many were actually correct
- **Range**: 0.0 to 1.0 (higher is better)
- **Macro**: Unweighted mean across all classes
- **Weighted**: Weighted by class support (number of true instances)

#### Recall (Macro & Weighted)
- **What it measures**: Of all actual positives, how many were correctly identified
- **Range**: 0.0 to 1.0 (higher is better)
- **Macro**: Unweighted mean across all classes
- **Weighted**: Weighted by class support

#### F1 Score (Macro & Weighted)
- **What it measures**: Harmonic mean of precision and recall
- **Range**: 0.0 to 1.0 (higher is better)
- **Formula**: `2 * (precision * recall) / (precision + recall)`
- **Macro**: Unweighted mean across all classes
- **Weighted**: Weighted by class support

### 3. Regression Metrics (Auto-detected)

Automatically calculated when dataset has `target` or `value` fields with numeric values.

#### MSE (Mean Squared Error)
- **What it measures**: Average squared difference between predictions and actual values
- **Lower is better**: Lower MSE = better predictions
- **Formula**: `mean((y_pred - y_true)²)`

#### RMSE (Root Mean Squared Error)
- **What it measures**: Square root of MSE (in same units as target)
- **Lower is better**: Lower RMSE = better predictions
- **Formula**: `sqrt(MSE)`

#### MAE (Mean Absolute Error)
- **What it measures**: Average absolute difference between predictions and actual values
- **Lower is better**: Lower MAE = better predictions
- **Formula**: `mean(|y_pred - y_true|)`

#### R² (R-squared / Coefficient of Determination)
- **What it measures**: Proportion of variance explained by the model
- **Range**: -∞ to 1.0 (higher is better, 1.0 = perfect fit)
- **Formula**: `1 - (SS_res / SS_tot)`
- **Interpretation**:
  - R² = 1.0: Perfect predictions
  - R² = 0.0: Model performs as well as predicting the mean
  - R² < 0.0: Model performs worse than predicting the mean

## How It Works

### Auto-Detection

The pipeline automatically detects task type from your dataset:

1. **Classification**: If dataset has `label` or `output` fields with text/class labels
2. **Regression**: If dataset has `target` or `value` fields with numeric values
3. **Generation**: Default fallback (only perplexity/loss calculated)

### Prediction Extraction

For classification and regression tasks, the model generates text, and predictions are extracted:

- **Classification**: Extracts class label from generated text using regex patterns
- **Regression**: Extracts numeric value from generated text

### Evaluation Process

1. **Base Model Evaluation**: Evaluates base model before training (baseline)
2. **Training**: Fine-tunes model with LoRA
3. **Fine-Tuned Evaluation**: Evaluates merged model after training
4. **Task Metrics**: If applicable, calculates classification/regression metrics
5. **Report Generation**: Compares base vs fine-tuned performance

## Example Output

```
📊 GENERATING IMPROVEMENT REPORT
======================================================================
📈 EVALUATION METRICS:
   Base Model Eval Loss:     2.3456
   Fine-Tuned Eval Loss:     1.8901
   Improvement:              +0.4555 (+19.42%)

   Base Model Perplexity:    10.43
   Fine-Tuned Perplexity:    6.62
   Improvement:              +3.81 (+36.53%)

   📊 Classification Metrics:
      Accuracy: 0.8500
      Precision (macro): 0.8200
      Recall (macro): 0.8300
      F1 (macro): 0.8250
      F1 (weighted): 0.8400

✅ MODEL IMPROVED: Loss decreased by 19.42%
```

## Configuration

In your config, you can control task metrics:

```python
config = FineTuneConfig(
    # ... other config ...
    enable_task_metrics=True,  # Enable classification/regression metrics
    task_type="auto",  # "auto", "classification", "regression", "generation"
)
```

## Dataset Format

### For Classification:
```json
{
  "messages": [
    {"role": "user", "content": "Classify this text"},
    {"role": "assistant", "content": "positive"}
  ]
}
```
or
```json
{
  "text": "Input text",
  "label": "positive"
}
```

### For Regression:
```json
{
  "messages": [
    {"role": "user", "content": "Predict the price"},
    {"role": "assistant", "content": "125.50"}
  ]
}
```
or
```json
{
  "text": "Input text",
  "target": 125.50
}
```

## Notes

- Task metrics are evaluated on a subset (50 samples) for efficiency
- Classification/regression metrics require the model to generate text and extract predictions
- If extraction fails, only perplexity/loss metrics are reported
- Metrics are included in the improvement report returned by the training function

