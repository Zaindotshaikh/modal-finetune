"""
Together.ai Evaluation Pipeline
1. Evaluate base model from HuggingFace
2. Evaluate fine-tuned model from HuggingFace (uploaded by Together.ai)
3. Compare results

This pipeline assumes Together.ai has already fine-tuned and uploaded the model to HF.
"""

import modal
import json
import time
import os
from modal_evaluation import app as eval_app, run_evaluation

# Configuration
BASE_MODEL = "Manjil246/my-testmodel"
FINE_TUNED_MODEL = "Manjil246/finetuned"
TEST_SET = "test.jsonl"  # Local JSONL file

EVAL_CONFIG = {
    "model_type": "causal_lm",
    "metric": "perplexity",  # Will run both perplexity and F1
    "max_length": 512,
    "batch_size": 4,
}

# HuggingFace token (if needed for private models) - load from environment
# Do NOT hardcode tokens in source. Set `HUGGINGFACE_TOKEN` in your environment
HF_TOKEN = os.environ.get("HUGGINGFACE_TOKEN")


def run_together_ai_pipeline():
    """
    Together.ai Evaluation Pipeline: Evaluate base model and fine-tuned model from HuggingFace
    """
    print("=" * 70)
    print("🚀 TOGETHER.AI EVALUATION PIPELINE")
    print("=" * 70)
    print(f"Base Model: {BASE_MODEL}")
    print(f"Fine-tuned Model: {FINE_TUNED_MODEL}")
    print(f"Test Set: {TEST_SET}")
    print()
    
    results = {
        "pipeline_start_time": int(time.time()),
        "base_model": BASE_MODEL,
        "fine_tuned_model": FINE_TUNED_MODEL,
        "test_set": TEST_SET,
        "pipeline_type": "together_ai_hf_models",
    }
    
    # Read test.jsonl locally and pass as inline data
    test_data_inline = None
    if os.path.exists(TEST_SET) and TEST_SET.endswith(".jsonl"):
        print(f"   Reading test file: {TEST_SET}")
        with open(TEST_SET, "r", encoding="utf-8") as f:
            test_data_inline = f.read()
        test_set_path_remote = TEST_SET
    else:
        test_set_path_remote = TEST_SET
    
    # ========================================================================
    # STEP 1: Evaluate Base Model - Perplexity
    # ========================================================================
    print("1️⃣  EVALUATING BASE MODEL - PERPLEXITY (FROM HUGGINGFACE)")
    print("-" * 70)
    print(f"Model: {BASE_MODEL}")
    
    try:
        with eval_app.run():
            result_base_perplexity = run_evaluation.remote(
                model_path=BASE_MODEL,
                test_set_path=test_set_path_remote,
                model_type=EVAL_CONFIG["model_type"],
                metric="perplexity",
                max_length=EVAL_CONFIG["max_length"],
                batch_size=EVAL_CONFIG["batch_size"],
                hf_token=HF_TOKEN,
                test_data_inline=test_data_inline,
            )
        
        baseline_perplexity = result_base_perplexity.get("improved_score", 0.0)
        baseline_samples = result_base_perplexity.get("num_samples", 0)
        
        if baseline_samples == 0:
            print(f"❌ Base perplexity evaluation failed: 0 samples processed")
            results["error"] = "Base perplexity evaluation processed 0 samples"
            return results
        
        print(f"✅ Base Model Perplexity: {baseline_perplexity:.4f}")
        print(f"   Samples processed: {baseline_samples}")
        results["base_model_evaluation_perplexity"] = result_base_perplexity
        results["baseline_perplexity"] = baseline_perplexity
        
    except Exception as e:
        print(f"❌ Base perplexity evaluation failed: {e}")
        results["error"] = f"Base perplexity evaluation failed: {str(e)}"
        import traceback
        traceback.print_exc()
        return results
    
    # ========================================================================
    # STEP 1b: Evaluate Base Model - F1 Score (COMMENTED OUT)
    # ========================================================================
    # F1 Score evaluation temporarily disabled
    baseline_f1 = float('nan')
    result_base_f1 = {}
    results["base_model_evaluation_f1"] = {"status": "disabled"}
    results["baseline_f1"] = baseline_f1
    
    # print("\n1️⃣b EVALUATING BASE MODEL - F1 SCORE (FROM HUGGINGFACE)")
    # print("-" * 70)
    # print(f"Model: {BASE_MODEL}")
    # 
    # try:
    #     with eval_app.run():
    #         result_base_f1 = run_evaluation.remote(
    #             model_path=BASE_MODEL,
    #             test_set_path=test_set_path_remote,
    #             model_type=EVAL_CONFIG["model_type"],
    #             metric="f1_score",
    #             max_length=EVAL_CONFIG["max_length"],
    #             batch_size=EVAL_CONFIG["batch_size"],
    #             hf_token=HF_TOKEN,
    #             test_data_inline=test_data_inline,
    #         )
    #     
    #     baseline_f1 = result_base_f1.get("improved_score", 0.0)
    #     baseline_f1_samples = result_base_f1.get("num_samples", 0)
    #     
    #     if baseline_f1_samples == 0:
    #         print(f"⚠️  Base F1 evaluation: 0 samples processed (may be normal for F1)")
    #     
    #     print(f"✅ Base Model F1 Score: {baseline_f1:.4f}")
    #     print(f"   Samples processed: {baseline_f1_samples}")
    #     results["base_model_evaluation_f1"] = result_base_f1
    #     results["baseline_f1"] = baseline_f1
    #     
    # except Exception as e:
    #     print(f"⚠️  Base F1 evaluation failed: {e}")
    #     print("   Continuing with perplexity only...")
    #     baseline_f1 = float('nan')
    #     result_base_f1 = {}
    #     results["base_model_evaluation_f1"] = {"error": str(e)}
    #     results["baseline_f1"] = baseline_f1
    
    # ========================================================================
    # STEP 2: Evaluate Fine-Tuned Model - Perplexity
    # ========================================================================
    print("\n2️⃣  EVALUATING FINE-TUNED MODEL - PERPLEXITY (FROM HUGGINGFACE - TOGETHER.AI)")
    print("-" * 70)
    print(f"Model: {FINE_TUNED_MODEL}")
    print("   (Uploaded by Together.ai)")
    
    try:
        with eval_app.run():
            result_ft_perplexity = run_evaluation.remote(
                model_path=FINE_TUNED_MODEL,
                test_set_path=test_set_path_remote,
                model_type=EVAL_CONFIG["model_type"],
                metric="perplexity",
                max_length=EVAL_CONFIG["max_length"],
                batch_size=EVAL_CONFIG["batch_size"],
                hf_token=HF_TOKEN,
                test_data_inline=test_data_inline,
            )
        
        improved_perplexity = result_ft_perplexity.get("improved_score", 0.0)
        ft_samples = result_ft_perplexity.get("num_samples", 0)
        
        if ft_samples == 0:
            print(f"❌ Fine-tuned perplexity evaluation failed: 0 samples processed")
            results["error"] = "Fine-tuned perplexity evaluation processed 0 samples"
            results["fine_tuned_model_evaluation_perplexity"] = result_ft_perplexity
            return results
        
        print(f"✅ Fine-Tuned Model Perplexity: {improved_perplexity:.4f}")
        print(f"   Samples processed: {ft_samples}")
        results["fine_tuned_model_evaluation_perplexity"] = result_ft_perplexity
        results["improved_perplexity"] = improved_perplexity
        results["fine_tuned_samples"] = ft_samples
        
    except Exception as e:
        print(f"❌ Fine-tuned perplexity evaluation failed: {e}")
        results["error"] = f"Fine-tuned perplexity evaluation failed: {str(e)}"
        import traceback
        traceback.print_exc()
        return results
    
    # ========================================================================
    # STEP 2b: Evaluate Fine-Tuned Model - F1 Score (COMMENTED OUT)
    # ========================================================================
    # F1 Score evaluation temporarily disabled
    improved_f1 = float('nan')
    result_ft_f1 = {}
    results["fine_tuned_model_evaluation_f1"] = {"status": "disabled"}
    results["improved_f1"] = improved_f1
    
    # print("\n2️⃣b EVALUATING FINE-TUNED MODEL - F1 SCORE (FROM HUGGINGFACE - TOGETHER.AI)")
    # print("-" * 70)
    # print(f"Model: {FINE_TUNED_MODEL}")
    # 
    # try:
    #     with eval_app.run():
    #         result_ft_f1 = run_evaluation.remote(
    #             model_path=FINE_TUNED_MODEL,
    #             test_set_path=test_set_path_remote,
    #             model_type=EVAL_CONFIG["model_type"],
    #             metric="f1_score",
    #             max_length=EVAL_CONFIG["max_length"],
    #             batch_size=EVAL_CONFIG["batch_size"],
    #             hf_token=HF_TOKEN,
    #             test_data_inline=test_data_inline,
    #         )
    #     
    #     improved_f1 = result_ft_f1.get("improved_score", 0.0)
    #     ft_f1_samples = result_ft_f1.get("num_samples", 0)
    #     
    #     if ft_f1_samples == 0:
    #         print(f"⚠️  Fine-tuned F1 evaluation: 0 samples processed (may be normal for F1)")
    #     
    #     print(f"✅ Fine-Tuned Model F1 Score: {improved_f1:.4f}")
    #     print(f"   Samples processed: {ft_f1_samples}")
    #     results["fine_tuned_model_evaluation_f1"] = result_ft_f1
    #     results["improved_f1"] = improved_f1
    #     
    # except Exception as e:
    #     print(f"⚠️  Fine-tuned F1 evaluation failed: {e}")
    #     print("   Continuing with perplexity only...")
    #     improved_f1 = float('nan')
    #     result_ft_f1 = {}
    #     results["fine_tuned_model_evaluation_f1"] = {"error": str(e)}
    #     results["improved_f1"] = improved_f1
    
    # ========================================================================
    # STEP 3: Generate Final Comparison
    # ========================================================================
    print("\n3️⃣  FINAL COMPARISON")
    print("=" * 70)
    
    baseline_hash = result_base_perplexity.get("eval_set_hash", "")
    ft_hash = result_ft_perplexity.get("eval_set_hash", "")
    
    if baseline_hash == ft_hash:
        print(f"✅ Test set hash verified (same test set used)")
    else:
        print(f"⚠️  Test set hashes don't match!")
        print(f"   Base hash: {baseline_hash[:16]}...")
        print(f"   FT hash: {ft_hash[:16]}...")
    
    print("\n" + "-" * 70)
    print("📊 PERPLEXITY METRIC RESULTS")
    print("-" * 70)
    
    # Calculate perplexity improvement (lower is better)
    # 
    # Standard formula from research: (PP_baseline - PP_enhanced) / PP_baseline × 100%
    # Reference: Stanford NLP, Jurafsky & Martin (2023)
    # 
    # Example calculations:
    # - Baseline: 1000, Improved: 700 → (1000-700)/1000 × 100% = 30% improvement
    # - Baseline: 1000, Improved: 100 → (1000-100)/1000 × 100% = 90% improvement
    # - Baseline: 100, Improved: 120 → (100-120)/100 × 100% = -20% (20% degradation)
    #
    # Note: High percentages (e.g., 90%+) are valid if perplexity drops significantly
    # This indicates substantial model improvement
    
    # Validate inputs
    import math
    is_baseline_valid = (baseline_perplexity > 0 and 
                        not math.isnan(baseline_perplexity) and 
                        not math.isinf(baseline_perplexity))
    is_improved_valid = (improved_perplexity > 0 and 
                        not math.isnan(improved_perplexity) and 
                        not math.isinf(improved_perplexity))
    
    if not is_baseline_valid or not is_improved_valid:
        print("⚠️  Warning: Invalid perplexity values detected")
        perplexity_delta = 0.0
        perplexity_improvement_pct = 0.0
        perplexity_is_improved = False
    else:
        perplexity_delta = baseline_perplexity - improved_perplexity
        perplexity_is_improved = improved_perplexity < baseline_perplexity
        
        # Standard percentage improvement formula
        # For perplexity: lower is better, so reduction = improvement
        # Formula: (baseline - improved) / baseline × 100%
        # Example: (1000 - 700) / 1000 × 100% = 30% improvement
        # Example: (1000 - 50) / 1000 × 100% = 95% improvement (valid for large reductions)
        perplexity_improvement_pct = (perplexity_delta / baseline_perplexity) * 100
        
        # Note: Percentage can exceed 100% if improved perplexity is very low
        # This is mathematically valid and indicates exceptional improvement
    
    print(f"Baseline Perplexity: {baseline_perplexity:,.4f} ({baseline_samples} samples)")
    print(f"Fine-tuned Perplexity: {improved_perplexity:,.4f} ({ft_samples} samples)")
    print(f"Delta: {perplexity_delta:,.4f}")
    
    # Display improvement with proper formatting
    if perplexity_is_improved and is_baseline_valid and is_improved_valid:
        print(f"Improvement: {abs(perplexity_improvement_pct):.2f}% improvement")
        print(f"  → Perplexity reduced by {abs(perplexity_improvement_pct):.2f}% (lower is better)")
    elif not perplexity_is_improved and is_baseline_valid and is_improved_valid:
        print(f"Change: {abs(perplexity_improvement_pct):.2f}% degradation")
        print(f"  → Perplexity increased by {abs(perplexity_improvement_pct):.2f}% (worse performance)")
    else:
        print(f"⚠️  Cannot calculate improvement: Invalid values")
    
    print(f"Status: {'✅ IMPROVED' if perplexity_is_improved else '❌ NO IMPROVEMENT'}")
    
    # F1 Score evaluation commented out
    f1_delta = 0.0
    f1_improvement_pct = 0.0
    f1_is_improved = False
    
    # # Calculate F1 improvement (higher is better)
    # if not (baseline_f1 != baseline_f1 or improved_f1 != improved_f1):  # Check for NaN
    #     print("\n" + "-" * 70)
    #     print("📊 F1 SCORE METRIC RESULTS")
    #     print("-" * 70)
    #     
    #     f1_delta = improved_f1 - baseline_f1
    #     f1_improvement_pct = (f1_delta / baseline_f1) * 100 if baseline_f1 > 0 else 0
    #     f1_is_improved = improved_f1 > baseline_f1
    #     
    #     print(f"Baseline F1 Score: {baseline_f1:.4f}")
    #     print(f"Fine-tuned F1 Score: {improved_f1:.4f}")
    #     print(f"Delta: {f1_delta:.4f}")
    #     print(f"Improvement: {abs(f1_improvement_pct):.2f}% {'increase' if f1_is_improved else 'decrease'}")
    #     print(f"Status: {'✅ IMPROVED' if f1_is_improved else '❌ NO IMPROVEMENT'}")
    # else:
    #     print("\n⚠️  F1 Score: Not available (evaluation failed or not supported)")
    #     f1_delta = 0.0
    #     f1_improvement_pct = 0.0
    #     f1_is_improved = False
    
    # Overall summary
    print("\n" + "=" * 70)
    print("📈 OVERALL IMPROVEMENT SUMMARY")
    print("=" * 70)
    if is_baseline_valid and is_improved_valid:
        if perplexity_is_improved:
            print(f"Perplexity: {abs(perplexity_improvement_pct):.2f}% improvement")
            print(f"  → Model performance improved by {abs(perplexity_improvement_pct):.2f}%")
        else:
            print(f"Perplexity: {abs(perplexity_improvement_pct):.2f}% degradation")
            print(f"  → Model performance decreased by {abs(perplexity_improvement_pct):.2f}%")
    else:
        print(f"⚠️  Perplexity: Cannot calculate (invalid values)")
    
    # F1 Score commented out
    # if not (baseline_f1 != baseline_f1 or improved_f1 != improved_f1):
    #     print(f"F1 Score: {abs(f1_improvement_pct):.2f}% {'improvement' if f1_is_improved else 'degradation'}")
    
    overall_improved = perplexity_is_improved and is_baseline_valid and is_improved_valid
    print(f"\nOverall Status: {'✅ MODEL IMPROVED' if overall_improved else '❌ NO IMPROVEMENT'}")
    
    # Final output (SYNCORA format)
    final_output = {
        "baseline_model": BASE_MODEL,
        "fine_tuned_model": FINE_TUNED_MODEL,
        "test_set": TEST_SET,
        "eval_set_hash": baseline_hash,
        "metrics": {
            "perplexity": {
                "baseline_score": round(baseline_perplexity, 4),
                "improved_score": round(improved_perplexity, 4),
                "improvement_delta": round(perplexity_delta, 4),
                "improvement_percentage": round(abs(perplexity_improvement_pct), 2),
                "is_improved": perplexity_is_improved,
            },
            # "f1_score": {
            #     "baseline_score": round(baseline_f1, 4) if not (baseline_f1 != baseline_f1) else None,
            #     "improved_score": round(improved_f1, 4) if not (improved_f1 != improved_f1) else None,
            #     "improvement_delta": round(f1_delta, 4) if not (baseline_f1 != baseline_f1 or improved_f1 != improved_f1) else None,
            #     "improvement_percentage": round(abs(f1_improvement_pct), 2) if not (baseline_f1 != baseline_f1 or improved_f1 != improved_f1) else None,
            #     "is_improved": f1_is_improved if not (baseline_f1 != baseline_f1 or improved_f1 != improved_f1) else None,
            # }
        },
        "overall_improvement_percentage": {
            "perplexity": round(abs(perplexity_improvement_pct), 2) if perplexity_is_improved else -round(abs(perplexity_improvement_pct), 2),
            # "f1_score": round(abs(f1_improvement_pct), 2) if not (baseline_f1 != baseline_f1 or improved_f1 != improved_f1) else None,
        },
        "model_weights_hash": result_ft_perplexity.get("model_weights_hash"),
        "evaluation_code_hash": result_ft_perplexity.get("evaluation_code_hash", "placeholder"),
        "timestamp": int(time.time()),
        "signature": result_ft_perplexity.get("signature", "placeholder"),
    }
    
    results["final_output"] = final_output
    results["pipeline_end_time"] = int(time.time())
    results["pipeline_duration_seconds"] = results["pipeline_end_time"] - results["pipeline_start_time"]
    
    print("\n" + "=" * 70)
    print("📊 FINAL EVALUATION OUTPUT (SYNCORA Format)")
    print("=" * 70)
    print(json.dumps(final_output, indent=2))
    print("=" * 70)
    
    return results


if __name__ == "__main__":
    output_file = "together_ai_eval_results.json"
    
    try:
        results = run_together_ai_pipeline()
        
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n💾 Results saved to: {output_file}")
        
        if "error" in results:
            print(f"\n❌ Pipeline failed: {results['error']}")
            exit(1)
        else:
            print("\n" + "=" * 70)
            print("✅ TOGETHER.AI EVALUATION PIPELINE COMPLETE - ALL STEPS SUCCESSFUL")
            print("=" * 70)
            print(f"Duration: {results.get('pipeline_duration_seconds', 0)} seconds")
            print(f"Base Perplexity: {results.get('baseline_perplexity', 0):.4f}")
            print(f"Fine-tuned Perplexity: {results.get('improved_perplexity', 0):.4f}")
            # F1 Score commented out
            # if 'baseline_f1' in results and not (results.get('baseline_f1', 0) != results.get('baseline_f1', 0)):
            #     print(f"Base F1 Score: {results.get('baseline_f1', 0):.4f}")
            #     print(f"Fine-tuned F1 Score: {results.get('improved_f1', 0):.4f}")
            exit(0)
        
    except Exception as e:
        with open(output_file, "w") as f:
            json.dump({"error": str(e)}, f, indent=2)
        print(f"\n💾 Results saved to: {output_file}")
        print(f"\n❌ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

