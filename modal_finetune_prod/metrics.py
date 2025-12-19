"""
Evaluation metrics for classification and regression tasks
"""
import math
import re
from typing import Dict, List, Any, Optional, Tuple
import numpy as np


def extract_prediction_from_text(
    generated_text: str,
    task_type: str = "classification"
) -> Optional[Any]:
    """
    Extract prediction from generated text
    
    Args:
        generated_text: Model generated text
        task_type: "classification" or "regression"
    
    Returns:
        Extracted prediction (label/class for classification, float for regression)
    """
    if task_type == "classification":
        # Try to extract class label from text
        # Common patterns: "Class: X", "Label: Y", "Category: Z", or just the class name
        patterns = [
            r'(?:class|label|category|answer)[\s:]+([A-Za-z0-9_]+)',
            r'^([A-Za-z0-9_]+)\s*$',  # Single word
            r'([A-Za-z0-9_]+)[\s.,;!?]*$',  # Last word before punctuation
        ]
        
        for pattern in patterns:
            match = re.search(pattern, generated_text, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        
        # Fallback: return first word
        words = generated_text.strip().split()
        if words:
            return words[0]
        return None
    
    elif task_type == "regression":
        # Extract numeric value
        # Try to find numbers in the text
        numbers = re.findall(r'-?\d+\.?\d*', generated_text)
        if numbers:
            try:
                return float(numbers[0])
            except ValueError:
                return None
        return None
    
    return None


def calculate_classification_metrics(
    predictions: List[str],
    ground_truth: List[str],
    labels: Optional[List[str]] = None
) -> Dict[str, float]:
    """
    Calculate classification metrics: accuracy, precision, recall, F1
    
    Args:
        predictions: List of predicted labels
        ground_truth: List of true labels
        labels: Optional list of all possible labels (for multi-class)
    
    Returns:
        Dictionary with accuracy, precision, recall, F1 (macro and weighted)
    """
    if len(predictions) != len(ground_truth):
        raise ValueError(f"Predictions and ground truth must have same length: {len(predictions)} vs {len(ground_truth)}")
    
    if len(predictions) == 0:
        return {
            "accuracy": 0.0,
            "precision_macro": 0.0,
            "recall_macro": 0.0,
            "f1_macro": 0.0,
            "precision_weighted": 0.0,
            "recall_weighted": 0.0,
            "f1_weighted": 0.0,
        }
    
    # Get all unique labels
    if labels is None:
        labels = sorted(set(predictions + ground_truth))
    
    # Calculate accuracy
    correct = sum(1 for p, g in zip(predictions, ground_truth) if p == g)
    accuracy = correct / len(predictions)
    
    # Calculate per-class metrics
    tp = {}  # True positives
    fp = {}  # False positives
    fn = {}  # False negatives
    
    for label in labels:
        tp[label] = sum(1 for p, g in zip(predictions, ground_truth) if p == label and g == label)
        fp[label] = sum(1 for p, g in zip(predictions, ground_truth) if p == label and g != label)
        fn[label] = sum(1 for p, g in zip(predictions, ground_truth) if p != label and g == label)
    
    # Calculate precision, recall, F1 per class
    precisions = []
    recalls = []
    f1_scores = []
    weights = []
    
    for label in labels:
        precision = tp[label] / (tp[label] + fp[label]) if (tp[label] + fp[label]) > 0 else 0.0
        recall = tp[label] / (tp[label] + fn[label]) if (tp[label] + fn[label]) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        weights.append(tp[label] + fn[label])  # Support (number of true instances)
    
    # Macro averages (unweighted mean)
    precision_macro = sum(precisions) / len(precisions) if precisions else 0.0
    recall_macro = sum(recalls) / len(recalls) if recalls else 0.0
    f1_macro = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0
    
    # Weighted averages (weighted by support)
    total_weight = sum(weights)
    if total_weight > 0:
        precision_weighted = sum(p * w for p, w in zip(precisions, weights)) / total_weight
        recall_weighted = sum(r * w for r, w in zip(recalls, weights)) / total_weight
        f1_weighted = sum(f * w for f, w in zip(f1_scores, weights)) / total_weight
    else:
        precision_weighted = 0.0
        recall_weighted = 0.0
        f1_weighted = 0.0
    
    return {
        "accuracy": accuracy,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_weighted": precision_weighted,
        "recall_weighted": recall_weighted,
        "f1_weighted": f1_weighted,
    }


def calculate_regression_metrics(
    predictions: List[float],
    ground_truth: List[float]
) -> Dict[str, float]:
    """
    Calculate regression metrics: MSE, RMSE, MAE, R2
    
    Args:
        predictions: List of predicted values
        ground_truth: List of true values
    
    Returns:
        Dictionary with MSE, RMSE, MAE, R2
    """
    if len(predictions) != len(ground_truth):
        raise ValueError(f"Predictions and ground truth must have same length: {len(predictions)} vs {len(ground_truth)}")
    
    if len(predictions) == 0:
        return {
            "mse": 0.0,
            "rmse": 0.0,
            "mae": 0.0,
            "r2": 0.0,
        }
    
    # Convert to numpy arrays
    y_pred = np.array(predictions, dtype=float)
    y_true = np.array(ground_truth, dtype=float)
    
    # Remove NaN and Inf values
    valid_mask = np.isfinite(y_pred) & np.isfinite(y_true)
    if not np.any(valid_mask):
        return {
            "mse": float('nan'),
            "rmse": float('nan'),
            "mae": float('nan'),
            "r2": float('nan'),
        }
    
    y_pred = y_pred[valid_mask]
    y_true = y_true[valid_mask]
    
    if len(y_pred) == 0:
        return {
            "mse": float('nan'),
            "rmse": float('nan'),
            "mae": float('nan'),
            "r2": float('nan'),
        }
    
    # Calculate metrics
    mse = np.mean((y_pred - y_true) ** 2)
    rmse = math.sqrt(mse)
    mae = np.mean(np.abs(y_pred - y_true))
    
    # R2 score
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    
    return {
        "mse": float(mse),
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
    }


def evaluate_task_metrics(
    model,
    tokenizer,
    eval_dataset,
    task_type: str = "auto",  # "auto", "classification", "regression", "generation"
    max_new_tokens: int = 100,
    temperature: float = 0.7,
    device: str = "cuda"
) -> Dict[str, Any]:
    """
    Evaluate model on classification or regression task
    
    Args:
        model: Fine-tuned model
        tokenizer: Tokenizer
        eval_dataset: Evaluation dataset (with 'text' and optionally 'label' or 'target')
        task_type: Task type ("auto", "classification", "regression", "generation")
        max_new_tokens: Maximum tokens to generate
        temperature: Generation temperature
        device: Device to run on
    
    Returns:
        Dictionary with task-specific metrics
    """
    import torch
    
    model.eval()
    predictions = []
    ground_truth = []
    
    # Determine task type from dataset
    if task_type == "auto":
        # Check if dataset has 'label' (classification) or 'target' (regression)
        sample = eval_dataset[0] if len(eval_dataset) > 0 else {}
        if "label" in sample:
            task_type = "classification"
        elif "target" in sample or "value" in sample:
            task_type = "regression"
        else:
            task_type = "generation"  # Default to generation task
    
    print(f"   🔍 Detected task type: {task_type}")
    
    # Generate predictions
    with torch.no_grad():
        for i, example in enumerate(eval_dataset):
            try:
                # Get input text
                if isinstance(example, dict):
                    input_text = example.get("text", example.get("input", ""))
                    if task_type == "classification":
                        true_label = example.get("label", example.get("output", ""))
                    elif task_type == "regression":
                        true_value = example.get("target", example.get("value", example.get("output", "")))
                        try:
                            true_value = float(true_value)
                        except (ValueError, TypeError):
                            continue
                    else:
                        true_label = example.get("output", "")
                else:
                    input_text = str(example)
                    true_label = ""
                
                if not input_text:
                    continue
                
                # Tokenize input
                inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=512)
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                # Generate
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=temperature > 0,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
                
                # Decode
                generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
                # Remove input from generated text
                if input_text in generated_text:
                    generated_text = generated_text.replace(input_text, "").strip()
                
                # Extract prediction
                if task_type == "classification":
                    pred_label = extract_prediction_from_text(generated_text, "classification")
                    if pred_label and true_label:
                        predictions.append(pred_label)
                        ground_truth.append(str(true_label))
                elif task_type == "regression":
                    pred_value = extract_prediction_from_text(generated_text, "regression")
                    if pred_value is not None:
                        predictions.append(pred_value)
                        ground_truth.append(true_value)
                
            except Exception as e:
                if i < 5:  # Only print first few errors
                    print(f"   ⚠️  Error processing example {i}: {e}")
                continue
    
    # Calculate metrics
    results = {
        "task_type": task_type,
        "num_evaluated": len(predictions),
    }
    
    if task_type == "classification" and len(predictions) > 0:
        metrics = calculate_classification_metrics(predictions, ground_truth)
        results.update(metrics)
    elif task_type == "regression" and len(predictions) > 0:
        metrics = calculate_regression_metrics(predictions, ground_truth)
        results.update(metrics)
    else:
        results["error"] = "Could not calculate task-specific metrics"
    
    return results

