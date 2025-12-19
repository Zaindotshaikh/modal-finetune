"""
OPTIMIZED COMPLETE FINE-TUNING PIPELINE
Flow:
1. Evaluate base model on test dataset
2. Fine-tune base model on training dataset
3. Evaluate fine-tuned model on same test dataset
4. Compare results and show improvement

This pipeline is optimized to prevent perplexity increase issues.
"""

import json
import time
import os
import sys
import math
from typing import Optional, Union, List, Dict

# Fix Windows console encoding for emojis
if sys.platform == "win32":
    try:
        import io
        if hasattr(sys.stdout, 'buffer'):
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        if hasattr(sys.stderr, 'buffer'):
            sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
        os.environ["PYTHONIOENCODING"] = "utf-8"
    except:
        pass  # If it fails, continue without encoding fix

# Import Modal - no top-level imports of heavy libraries to avoid Windows DLL issues
import modal

# ============================================================================
# CONFIGURATION
# ============================================================================

# Model Configuration
BASE_MODEL = "Manjil246/my-testmodel"  # Same as evaluation pipeline

# Dataset Configuration - Supports multiple sources
# Option 1: Local JSONL files
TRAIN_SET_LOCAL = "train.jsonl"  # Local file path
TEST_SET_LOCAL = "test.jsonl"    # Local file path

# Option 2: HuggingFace datasets (set to None if using local files)
HF_TRAIN_DATASET = None  # e.g., "tatsu-lab/alpaca"
HF_TRAIN_SPLIT = None    # e.g., "train"
HF_TEST_DATASET = None   # e.g., "tatsu-lab/alpaca"
HF_TEST_SPLIT = None     # e.g., "test"

# Fine-tuning Configuration (Optimized to prevent degradation)
FINETUNE_CONFIG = {
    "num_epochs": 3,
    "learning_rate": 5e-6,  # More conservative (was 1e-5)
    "batch_size": 8,
    "gradient_accumulation_steps": 1,
    "max_length": 512,
    "validation_ratio": 0.1,  # 10% for validation
    "early_stopping_patience": 2,  # Stop if no improvement for 2 epochs
    "warmup_ratio": 0.1,  # 10% warmup (helps stability)
    "weight_decay": 0.01,  # Small weight decay (prevents overfitting)
    "max_grad_norm": 1.0,
    "lr_scheduler_type": "cosine",  # Cosine annealing (better than linear)
    "use_lora": False,  # Full fine-tuning
    "save_strategy": "epoch",
    "evaluation_strategy": "epoch",  # Note: parameter name is evaluation_strategy
    # Model Saving Configuration
    "save_model": True,  # Save the fine-tuned model to HuggingFace Hub
    "hf_model_id": None,  # Auto-generate if None, or set to "username/model-name"
}

# Evaluation Configuration (2025 Best Practice)
EVAL_CONFIG = {
    "model_type": "causal_lm",
    "metric": "perplexity",
    "max_length": 512,
    "batch_size": 8,  # Per requirements: batch_size=8 for perplexity
    "use_hf_evaluate_ppl": False,  # Use HF evaluate for perplexity (disabled - using manual calc)
    "enable_llm_judge": False,  # Enable LLM-as-judge comparison (can enable if needed)
    "judge_model_id": "prometheus-eval/prometheus-7b-v2.0",  # LLM judge model
}

# HuggingFace Token (for model upload) — do NOT hardcode tokens in source.
# Prefer setting the token in the environment: HUGGINGFACE_TOKEN
HF_TOKEN = os.environ.get("HUGGINGFACE_TOKEN")


# ============================================================================
# PIPELINE EXECUTION
# ============================================================================

def run_optimized_pipeline():
    """
    Complete optimized fine-tuning pipeline:
    1. Evaluate base model
    2. Fine-tune model
    3. Evaluate fine-tuned model
    4. Compare results
    """
    # Import Modal apps - these only import Modal, not heavy ML libraries
    from modal_evaluation import app as eval_app, run_evaluation
    from modal_finetune_optimized import app as finetune_app, run_optimized_finetune
    
    print("=" * 70)
    print("🚀 OPTIMIZED FINE-TUNING PIPELINE")
    print("=" * 70)
    print(f"Base Model: {BASE_MODEL}")
    print(f"Training: {TRAIN_SET_LOCAL if not HF_TRAIN_DATASET else HF_TRAIN_DATASET}")
    print(f"Testing: {TEST_SET_LOCAL if not HF_TEST_DATASET else HF_TEST_DATASET}")
    print()
    
    results = {
        "pipeline_start_time": int(time.time()),
        "base_model": BASE_MODEL,
        "pipeline_type": "optimized_finetuning",
        "config": {
            "finetune": FINETUNE_CONFIG,
            "eval": EVAL_CONFIG,
        },
    }
    
    # ========================================================================
    # STEP 1: Evaluate Base Model
    # ========================================================================
    print("1️⃣  EVALUATING BASE MODEL")
    print("-" * 70)
    print(f"Model: {BASE_MODEL}")
    print(f"Test Set: {TEST_SET_LOCAL if not HF_TEST_DATASET else HF_TEST_DATASET}")
    
    # Prepare test data
    test_data_inline = None
    test_set_path = TEST_SET_LOCAL
    
    if not HF_TEST_DATASET and os.path.exists(TEST_SET_LOCAL):
        print(f"   Reading test file: {TEST_SET_LOCAL}")
        with open(TEST_SET_LOCAL, "r", encoding="utf-8") as f:
            test_data_inline = f.read()
        test_set_path = TEST_SET_LOCAL
    elif HF_TEST_DATASET:
        test_set_path = HF_TEST_DATASET
        print(f"   Using HuggingFace dataset: {HF_TEST_DATASET}")
    
    try:
        with eval_app.run():
            result_base = run_evaluation.remote(
                model_path=BASE_MODEL,
                test_set_path=test_set_path,
                model_type=EVAL_CONFIG["model_type"],
                metric=EVAL_CONFIG["metric"],
                max_length=EVAL_CONFIG["max_length"],
                batch_size=EVAL_CONFIG["batch_size"],
                hf_token=HF_TOKEN,
                test_data_inline=test_data_inline,
                use_hf_evaluate_ppl=EVAL_CONFIG.get("use_hf_evaluate_ppl", False),
                enable_llm_judge=False,  # No base model comparison needed for base eval
                judge_model_id=EVAL_CONFIG.get("judge_model_id", "prometheus-eval/prometheus-7b-v2.0"),
            )
        
        baseline_score = result_base.get("improved_score", 0.0)
        baseline_perplexity = result_base.get("perplexity", baseline_score)
        baseline_rouge_l = result_base.get("rouge_l", None)
        baseline_samples = result_base.get("num_samples", 0)
        baseline_hash = result_base.get("eval_set_hash", "")
        
        if baseline_samples == 0:
            print(f"❌ Base evaluation failed: 0 samples processed")
            results["error"] = "Base evaluation processed 0 samples"
            return results
        
        print(f"✅ Base Model Evaluation Results:")
        print(f"   Perplexity: {baseline_perplexity:,.4f}")
        if baseline_rouge_l is not None:
            try:
                if isinstance(baseline_rouge_l, (int, float)) and not math.isnan(baseline_rouge_l):
                    print(f"   ROUGE-L:    {baseline_rouge_l:.4f}")
            except (TypeError, ValueError):
                # If baseline_rouge_l is not a number, skip
                pass
        print(f"   Samples processed: {baseline_samples}")
        print(f"   Test set hash: {baseline_hash[:16] if baseline_hash else 'N/A'}...")
        
        results["base_model_evaluation"] = result_base
        results["baseline_score"] = baseline_score
        results["baseline_perplexity"] = baseline_perplexity
        results["baseline_rouge_l"] = baseline_rouge_l
        results["baseline_samples"] = baseline_samples
        results["baseline_hash"] = baseline_hash
        
    except Exception as e:
        print(f"❌ Base evaluation failed: {e}")
        results["error"] = f"Base evaluation failed: {str(e)}"
        import traceback
        traceback.print_exc()
        return results
    
    # ========================================================================
    # STEP 2: Fine-tune Model
    # ========================================================================
    print("\n2️⃣  FINE-TUNING MODEL")
    print("-" * 70)
    print("   Using optimized configuration to prevent degradation:")
    print(f"   - Learning Rate: {FINETUNE_CONFIG['learning_rate']} (conservative)")
    print(f"   - Warmup: {FINETUNE_CONFIG['warmup_ratio']*100:.0f}% (stability)")
    print(f"   - Weight Decay: {FINETUNE_CONFIG['weight_decay']} (regularization)")
    print(f"   - Validation: {FINETUNE_CONFIG['validation_ratio']*100:.0f}% (overfitting detection)")
    print(f"   - Early Stopping: {FINETUNE_CONFIG['early_stopping_patience']} epochs patience")
    print(f"   - LR Scheduler: {FINETUNE_CONFIG['lr_scheduler_type']} (better convergence)")
    
    # Prepare training data
    train_data_source = TRAIN_SET_LOCAL
    test_data_source = TEST_SET_LOCAL
    
    if not HF_TRAIN_DATASET and os.path.exists(TRAIN_SET_LOCAL):
        print(f"   Reading training file: {TRAIN_SET_LOCAL}")
        with open(TRAIN_SET_LOCAL, "r", encoding="utf-8") as f:
            train_data_source = f.read()
    
    if not HF_TEST_DATASET and os.path.exists(TEST_SET_LOCAL):
        with open(TEST_SET_LOCAL, "r", encoding="utf-8") as f:
            test_data_source = f.read()
    
    try:
        with finetune_app.run():
            finetune_result = run_optimized_finetune.remote(
                base_model_id=BASE_MODEL,
                train_data_source=train_data_source,
                test_data_source=test_data_source,
                hf_train_dataset=HF_TRAIN_DATASET,
                hf_train_split=HF_TRAIN_SPLIT,
                hf_test_dataset=HF_TEST_DATASET,
                hf_test_split=HF_TEST_SPLIT,
                **FINETUNE_CONFIG,
                eval_batch_size=EVAL_CONFIG["batch_size"],
                hf_token=HF_TOKEN,  # Pass HF token for model upload
                # Comprehensive evaluation options (in-memory, before saving)
                enable_comprehensive_eval=True,  # Run comprehensive eval in-memory
                base_model_path=BASE_MODEL,  # For LLM-as-judge comparison
                enable_llm_judge=EVAL_CONFIG.get("enable_llm_judge", False),
                judge_model_id=EVAL_CONFIG.get("judge_model_id", "prometheus-eval/prometheus-7b-v2.0"),
                eval_max_length=EVAL_CONFIG["max_length"],
                eval_batch_size_for_generation=4,  # Batch size for text generation
            )
        
        # Get saved model ID from fine-tuning result
        saved_model_id = finetune_result.get("saved_model_id")
        training_loss = finetune_result.get("training_loss", 0.0)
        validation_loss = finetune_result.get("validation_loss", 0.0)
        
        # Use comprehensive evaluation results from fine-tuning (in-memory, before saving)
        # This avoids re-downloading the model from HuggingFace Hub
        print(f"\n   Using comprehensive evaluation results from fine-tuning (in-memory evaluation)...")
        eval_result = finetune_result.get("evaluation", {})
        improved_score = eval_result.get("score", 0.0)
        improved_perplexity = eval_result.get("perplexity", improved_score)
        improved_rouge_l = eval_result.get("rouge_l", None)  # From comprehensive eval
        improved_judge_win_rate = eval_result.get("judge_win_rate", None)  # From comprehensive eval
        ft_samples = eval_result.get("num_samples", 0)
        ft_hash = eval_result.get("eval_set_hash", "")
        
        if saved_model_id:
            print(f"   ✅ Model saved to HuggingFace Hub: {saved_model_id}")
            print(f"   💡 Evaluation was done in-memory before saving (no re-download needed)")
        
        if ft_samples == 0:
            print(f"❌ Fine-tuned evaluation failed: 0 samples processed")
            results["error"] = "Fine-tuned evaluation processed 0 samples"
            results["finetune_result"] = finetune_result
            return results
        
        print(f"✅ Fine-Tuned Model Evaluation Results:")
        print(f"   Perplexity: {improved_perplexity:,.4f}")
        if improved_rouge_l is not None:
            try:
                if isinstance(improved_rouge_l, (int, float)) and not math.isnan(improved_rouge_l):
                    print(f"   ROUGE-L:    {improved_rouge_l:.4f}")
            except (TypeError, ValueError):
                pass
        if improved_judge_win_rate is not None:
            try:
                if isinstance(improved_judge_win_rate, (int, float)) and not math.isnan(improved_judge_win_rate):
                    print(f"   LLM-as-judge Win Rate: {improved_judge_win_rate:.4f} ({improved_judge_win_rate*100:.1f}%)")
            except (TypeError, ValueError):
                pass
        print(f"   Samples processed: {ft_samples}")
        print(f"   Training Loss: {training_loss:.4f}")
        print(f"   Validation Loss: {validation_loss:.4f}")
        print(f"   Test set hash: {ft_hash[:16] if ft_hash else 'N/A'}...")
        
        # Check if model was saved (already retrieved above, but check again for display)
        saved_model_id = finetune_result.get("saved_model_id")
        saved_model_url = finetune_result.get("saved_model_url")
        
        if saved_model_id:
            print(f"\n💾 MODEL SAVED TO HUGGINGFACE HUB:")
            print(f"   ✅ Model ID: {saved_model_id}")
            print(f"   📍 URL: {saved_model_url}")
            print(f"   💡 Load later with: AutoModelForCausalLM.from_pretrained('{saved_model_id}')")
        else:
            print(f"\n⚠️  Model was not saved (check logs for errors)")
        
        results["finetune_result"] = finetune_result
        results["saved_model_id"] = saved_model_id
        results["saved_model_url"] = saved_model_url
        results["fine_tuned_model_evaluation"] = eval_result
        results["improved_score"] = improved_score
        results["improved_perplexity"] = improved_perplexity
        results["improved_rouge_l"] = improved_rouge_l
        results["improved_judge_win_rate"] = improved_judge_win_rate
        results["fine_tuned_samples"] = ft_samples
        results["fine_tuned_hash"] = ft_hash
        results["training_loss"] = training_loss
        results["validation_loss"] = validation_loss
        
    except Exception as e:
        print(f"❌ Fine-tuning failed: {e}")
        results["error"] = f"Fine-tuning failed: {str(e)}"
        import traceback
        traceback.print_exc()
        return results
    
    # ========================================================================
    # STEP 3: Compare Results
    # ========================================================================
    print("\n3️⃣  COMPARING RESULTS")
    print("-" * 70)
    
    # Verify same test set
    if baseline_hash == ft_hash:
        print(f"✅ Test set hash verified (same test set used)")
    else:
        print(f"⚠️  WARNING: Test set hashes don't match!")
        print(f"   Base hash: {baseline_hash[:16] if baseline_hash else 'N/A'}...")
        print(f"   FT hash: {ft_hash[:16] if ft_hash else 'N/A'}...")
    
    # Calculate improvement for BOTH metrics (2025 best practice)
    # math is already imported at top of file
    
    # Perplexity comparison (lower is better)
    is_baseline_ppl_valid = (baseline_perplexity > 0 and 
                            not math.isnan(baseline_perplexity) and 
                            not math.isinf(baseline_perplexity))
    is_improved_ppl_valid = (improved_perplexity > 0 and 
                            not math.isnan(improved_perplexity) and 
                            not math.isinf(improved_perplexity))
    
    # ROUGE-L comparison (higher is better)
    try:
        is_baseline_rouge_valid = (baseline_rouge_l is not None and 
                                  isinstance(baseline_rouge_l, (int, float)) and
                                  not math.isnan(baseline_rouge_l) and 
                                  baseline_rouge_l >= 0)
    except (TypeError, ValueError):
        is_baseline_rouge_valid = False
    
    try:
        is_improved_rouge_valid = (improved_rouge_l is not None and 
                                  isinstance(improved_rouge_l, (int, float)) and
                                  not math.isnan(improved_rouge_l) and 
                                  improved_rouge_l >= 0)
    except (TypeError, ValueError):
        is_improved_rouge_valid = False
    
    # LLM-as-judge win rate validation
    baseline_judge_win_rate = result_base.get("judge_win_rate", None)
    improved_judge_win_rate = results.get("improved_judge_win_rate", None)
    
    try:
        is_baseline_judge_valid = (baseline_judge_win_rate is not None and 
                                   isinstance(baseline_judge_win_rate, (int, float)) and
                                   not math.isnan(baseline_judge_win_rate) and 
                                   baseline_judge_win_rate >= 0)
    except (TypeError, ValueError):
        is_baseline_judge_valid = False
    
    try:
        is_improved_judge_valid = (improved_judge_win_rate is not None and 
                                   isinstance(improved_judge_win_rate, (int, float)) and
                                   not math.isnan(improved_judge_win_rate) and 
                                   improved_judge_win_rate >= 0)
    except (TypeError, ValueError):
        is_improved_judge_valid = False
    
    print(f"\n📊 COMPREHENSIVE EVALUATION COMPARISON (2025 Best Practice)")
    print("=" * 70)
    
    # Perplexity comparison
    if is_baseline_ppl_valid and is_improved_ppl_valid:
        perplexity_delta = baseline_perplexity - improved_perplexity
        perplexity_is_improved = improved_perplexity < baseline_perplexity
        
        # Standard percentage improvement formula (lower is better for perplexity)
        perplexity_improvement_pct = (perplexity_delta / baseline_perplexity) * 100
        
        print(f"\n1️⃣  PERPLEXITY METRIC (Lower is Better)")
        print(f"   Baseline:     {baseline_perplexity:,.4f}")
        print(f"   Fine-tuned:   {improved_perplexity:,.4f}")
        print(f"   Delta:        {perplexity_delta:,.4f}")
        
        if perplexity_is_improved:
            print(f"   ✅ Improvement: {abs(perplexity_improvement_pct):.2f}%")
            print(f"      → Perplexity reduced by {abs(perplexity_improvement_pct):.2f}% (lower is better)")
        else:
            print(f"   ❌ Degradation: {abs(perplexity_improvement_pct):.2f}%")
            print(f"      → Perplexity increased by {abs(perplexity_improvement_pct):.2f}% (worse performance)")
        
        results["perplexity_improvement_pct"] = perplexity_improvement_pct
        results["perplexity_is_improved"] = perplexity_is_improved
        results["perplexity_delta"] = perplexity_delta
    else:
        print(f"⚠️  PERPLEXITY METRIC - Invalid values")
        print(f"   Baseline: {baseline_perplexity}")
        print(f"   Fine-tuned: {improved_perplexity}")
        results["perplexity_improvement_pct"] = 0.0
        results["perplexity_is_improved"] = False
        results["perplexity_delta"] = 0.0
    
    # ROUGE-L comparison
    if is_baseline_rouge_valid and is_improved_rouge_valid:
        rouge_delta = improved_rouge_l - baseline_rouge_l
        rouge_is_improved = improved_rouge_l > baseline_rouge_l
        
        # Percentage improvement formula (higher is better for ROUGE-L)
        if baseline_rouge_l > 0:
            rouge_improvement_pct = (rouge_delta / baseline_rouge_l) * 100
        else:
            rouge_improvement_pct = 0.0
        
        print(f"\n2️⃣  ROUGE-L METRIC (Higher is Better - Generation Quality)")
        print(f"   Baseline:     {baseline_rouge_l:.4f}")
        print(f"   Fine-tuned:   {improved_rouge_l:.4f}")
        print(f"   Delta:        {rouge_delta:+.4f}")
        
        if rouge_is_improved:
            print(f"   ✅ Improvement: {rouge_improvement_pct:.2f}%")
            print(f"      → ROUGE-L increased by {rouge_improvement_pct:.2f}% (better generation quality)")
        else:
            print(f"   ❌ Degradation: {abs(rouge_improvement_pct):.2f}%")
            print(f"      → ROUGE-L decreased by {abs(rouge_improvement_pct):.2f}% (worse generation quality)")
        
        results["rouge_l_improvement_pct"] = rouge_improvement_pct
        results["rouge_l_is_improved"] = rouge_is_improved
        results["rouge_l_delta"] = rouge_delta
    else:
        print(f"\n2️⃣  ROUGE-L METRIC - Not available or invalid values")
        print(f"   Baseline: {baseline_rouge_l}")
        print(f"   Fine-tuned: {improved_rouge_l}")
        results["rouge_l_improvement_pct"] = 0.0
        results["rouge_l_is_improved"] = False
        results["rouge_l_delta"] = 0.0
    
    # LLM-as-judge comparison (win rate >55% indicates improvement)
    if is_improved_judge_valid:
        judge_win_rate = improved_judge_win_rate
        judge_is_improved = judge_win_rate > 0.55  # >55% win rate indicates improvement
        
        print(f"\n3️⃣  LLM-AS-JUDGE METRIC (Win Rate >55% = Improvement)")
        print(f"   Fine-tuned Win Rate: {judge_win_rate:.4f} ({judge_win_rate*100:.1f}%)")
        
        if judge_is_improved:
            print(f"   ✅ Improvement: Fine-tuned model wins {judge_win_rate*100:.1f}% of comparisons")
            print(f"      → Win rate >55% indicates fine-tuned model is better")
        else:
            print(f"   ⚠️  Neutral/Degraded: Win rate {judge_win_rate*100:.1f}% (need >55% for improvement)")
        
        results["judge_win_rate"] = judge_win_rate
        results["judge_is_improved"] = judge_is_improved
    else:
        print(f"\n3️⃣  LLM-AS-JUDGE METRIC - Not available")
        print(f"   Win Rate: {improved_judge_win_rate}")
        results["judge_win_rate"] = None
        results["judge_is_improved"] = False
    
    # Combined comparison results
    results["comparison"] = {
        "perplexity": {
            "baseline": baseline_perplexity if is_baseline_ppl_valid else None,
            "fine_tuned": improved_perplexity if is_improved_ppl_valid else None,
            "delta": results.get("perplexity_delta", 0.0),
            "improvement_percentage": results.get("perplexity_improvement_pct", 0.0),
            "is_improved": results.get("perplexity_is_improved", False),
        },
        "rouge_l": {
            "baseline": baseline_rouge_l if is_baseline_rouge_valid else None,
            "fine_tuned": improved_rouge_l if is_improved_rouge_valid else None,
            "delta": results.get("rouge_l_delta", 0.0),
            "improvement_percentage": results.get("rouge_l_improvement_pct", 0.0),
            "is_improved": results.get("rouge_l_is_improved", False),
        },
        "llm_judge": {
            "win_rate": results.get("judge_win_rate"),
            "is_improved": results.get("judge_is_improved", False),
            "threshold": 0.55,  # >55% win rate indicates improvement
        },
    }
    
    # ========================================================================
    # STEP 4: Generate Final Output
    # ========================================================================
    print("\n" + "=" * 70)
    print("📊 FINAL RESULTS SUMMARY")
    print("=" * 70)
    
    # Overall status based on both metrics
    ppl_improved = results.get("perplexity_is_improved", False)
    rouge_improved = results.get("rouge_l_is_improved", False)
    
    if ppl_improved and rouge_improved:
        overall_status = "✅ MODEL IMPROVED (Both metrics improved)"
    elif ppl_improved or rouge_improved:
        overall_status = "⚠️  MIXED RESULTS (One metric improved, one degraded)"
    else:
        overall_status = "❌ MODEL DEGRADED (Both metrics degraded)"
    
    print(f"\nOverall Status: {overall_status}")
    if is_baseline_ppl_valid and is_improved_ppl_valid:
        print(f"   Perplexity: {results.get('perplexity_improvement_pct', 0.0):.2f}%")
    if is_baseline_rouge_valid and is_improved_rouge_valid:
        print(f"   ROUGE-L: {results.get('rouge_l_improvement_pct', 0.0):.2f}%")
    
    # Final output (SYNCORA format)
    final_output = {
        "baseline_model": BASE_MODEL,
        "fine_tuned_model": f"{BASE_MODEL} (fine-tuned)",
        "metric": EVAL_CONFIG["metric"],
        "test_set": TEST_SET_LOCAL if not HF_TEST_DATASET else HF_TEST_DATASET,
        "eval_set_hash": baseline_hash,
        "baseline_score": round(baseline_score, 4) if is_baseline_ppl_valid else None,
        "improved_score": round(improved_score, 4) if is_improved_ppl_valid else None,
        "improvement_delta": round(results.get("perplexity_delta", 0.0), 4) if (is_baseline_ppl_valid and is_improved_ppl_valid) else None,
        "improvement_percentage": round(results.get("perplexity_improvement_pct", 0.0), 2) if (is_baseline_ppl_valid and is_improved_ppl_valid) else None,
        "is_improved": results.get("perplexity_is_improved", False) if (is_baseline_ppl_valid and is_improved_ppl_valid) else None,
        "model_weights_hash": eval_result.get("model_weights_hash"),
        "training_config": finetune_result.get("training_config", {}),
        "saved_model_id": saved_model_id,
        "saved_model_url": saved_model_url,
        "timestamp": int(time.time()),
    }
    
    results["final_output"] = final_output
    results["pipeline_end_time"] = int(time.time())
    results["pipeline_duration_seconds"] = results["pipeline_end_time"] - results["pipeline_start_time"]
    
    print("\n" + "=" * 70)
    print("📄 FINAL EVALUATION OUTPUT (SYNCORA Format)")
    print("=" * 70)
    print(json.dumps(final_output, indent=2))
    print("=" * 70)
    
    return results


if __name__ == "__main__":
    output_file = "optimized_pipeline_results.json"
    
    try:
        results = run_optimized_pipeline()
        
        # Save results
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n💾 Results saved to: {output_file}")
        
        # Also save human-readable summary
        summary_file = "optimized_pipeline_summary.txt"
        with open(summary_file, "w", encoding="utf-8") as f:
            f.write("=" * 70 + "\n")
            f.write("OPTIMIZED FINE-TUNING PIPELINE RESULTS\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"Base Model: {results.get('base_model', 'N/A')}\n")
            f.write(f"Pipeline Duration: {results.get('pipeline_duration_seconds', 0)} seconds\n\n")
            
            if "comparison" in results:
                comp = results["comparison"]
                f.write("COMPARISON:\n\n")
                
                # Perplexity comparison
                if "perplexity" in comp:
                    ppl = comp["perplexity"]
                    f.write("PERPLEXITY METRIC:\n")
                    f.write(f"  Baseline: {ppl.get('baseline', 'N/A')}\n")
                    f.write(f"  Fine-tuned: {ppl.get('fine_tuned', 'N/A')}\n")
                    f.write(f"  Improvement: {ppl.get('improvement_percentage', 0.0):.2f}%\n")
                    f.write(f"  Status: {'✅ IMPROVED' if ppl.get('is_improved') else '❌ DEGRADED'}\n\n")
                
                # ROUGE-L comparison
                if "rouge_l" in comp:
                    rouge = comp["rouge_l"]
                    f.write("ROUGE-L METRIC:\n")
                    f.write(f"  Baseline: {rouge.get('baseline', 'N/A')}\n")
                    f.write(f"  Fine-tuned: {rouge.get('fine_tuned', 'N/A')}\n")
                    f.write(f"  Improvement: {rouge.get('improvement_percentage', 0.0):.2f}%\n")
                    f.write(f"  Status: {'✅ IMPROVED' if rouge.get('is_improved') else '❌ DEGRADED'}\n")
            
            f.write("\n" + "=" * 70 + "\n")
        print(f"💾 Summary saved to: {summary_file}")
        
        if "error" in results:
            print(f"\n❌ Pipeline failed: {results['error']}")
            exit(1)
        else:
            print("\n" + "=" * 70)
            print("✅ PIPELINE COMPLETE - ALL STEPS SUCCESSFUL")
            print("=" * 70)
            print(f"Duration: {results.get('pipeline_duration_seconds', 0)} seconds ({results.get('pipeline_duration_seconds', 0)/60:.1f} minutes)")
            exit(0)
        
    except Exception as e:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump({"error": str(e)}, f, indent=2)
        print(f"\n💾 Results saved to: {output_file}")
        print(f"\n❌ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

