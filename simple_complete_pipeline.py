"""
SIMPLE COMPLETE PIPELINE - Different Approach
1. Evaluate base model (proven to work)
2. Fine-tune + evaluate in same container using IN-MEMORY model (no save/reload)
3. Compare results
"""

import modal
import json
import time
from modal_evaluation import app as eval_app, run_evaluation
from modal_finetune_simple import app as finetune_app, run_finetune_and_eval_simple

# Configuration - MATCHING TOGETHER.AI EXACTLY
BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
TRAIN_SET = "train.jsonl" 
TEST_SET = "test.jsonl"    

FINETUNE_CONFIG = {
    "train_file": "train.jsonl",  
    "num_epochs": 3,              
    "num_epochs": 3,              
    "learning_rate": 1e-5,        
    "batch_size": 8,              
    "use_lora": False,            
    "lr_scheduler_type": "linear", 
    "warmup_ratio": 0,           w
}

EVAL_CONFIG = {
    "model_type": "causal_lm",
    "metric": "perplexity",
    "max_length": 512,
    "batch_size": 4,
}


def run_simple_pipeline():
    """
    Simple pipeline using different approach
    """
    print("=" * 70)
    print("🚀 SIMPLE COMPLETE PIPELINE - DIFFERENT APPROACH")
    print("=" * 70)
    print(f"Base Model: {BASE_MODEL}")
    print(f"Test Set: {TEST_SET}")
    print()
    
    results = {
        "pipeline_start_time": int(time.time()),
        "base_model": BASE_MODEL,
        "test_set": TEST_SET,
    }
    
    # STEP 1: Evaluate Base Model
    print("1️⃣  EVALUATING BASE MODEL")
    print("-" * 70)
    
    # Read test.jsonl locally to pass as inline data
    import os
    test_data_inline = None
    if os.path.exists(TEST_SET) and TEST_SET.endswith(".jsonl"):
        print(f"   Reading test file: {TEST_SET}")
        with open(TEST_SET, "r", encoding="utf-8") as f:
            test_data_inline = f.read()
    
    try:
        with eval_app.run():
            result_base = run_evaluation.remote(
                model_path=BASE_MODEL,
                test_set_path=TEST_SET,
                model_type=EVAL_CONFIG["model_type"],
                metric=EVAL_CONFIG["metric"],
                max_length=EVAL_CONFIG["max_length"],
                batch_size=EVAL_CONFIG["batch_size"],
                test_data_inline=test_data_inline,  # Pass inline test data
            )
        
        baseline_score = result_base.get("improved_score", 0.0)
        baseline_samples = result_base.get("num_samples", 0)
        
        if baseline_samples == 0:
            print(f"❌ Base evaluation failed: 0 samples processed")
            results["error"] = "Base evaluation processed 0 samples"
            return results
        
        print(f"✅ Base Model Score: {baseline_score:.4f}")
        print(f"   Samples processed: {baseline_samples}")
        results["base_model_evaluation"] = result_base
        results["baseline_score"] = baseline_score
        results["baseline_samples"] = baseline_samples
        
    except Exception as e:
        print(f"❌ Base evaluation failed: {e}")
        results["error"] = f"Base evaluation failed: {str(e)}"
        import traceback
        traceback.print_exc()
        return results
    
    # STEP 2: Fine-tune + Evaluate (IN-MEMORY, no save/reload)
    print("\n2️⃣  FINE-TUNING + EVALUATING (IN-MEMORY MODEL)")
    print("-" * 70)
    print("   Using IN-MEMORY model - no save/reload issues!")
    print(f"   Training file: {TRAIN_SET}")
    print(f"   Test file: {TEST_SET}")
    print(f"   Config: Matching Together.ai exactly")
    
    # Read training file locally to pass as inline data
    import os
    train_data_inline = None
    test_data_inline = None
    if os.path.exists(TRAIN_SET) and TRAIN_SET.endswith(".jsonl"):
        print(f"   Reading training file: {TRAIN_SET}")
        with open(TRAIN_SET, "r", encoding="utf-8") as f:
            train_data_inline = f.read()
    if os.path.exists(TEST_SET) and TEST_SET.endswith(".jsonl"):
        print(f"   Reading test file: {TEST_SET}")
        with open(TEST_SET, "r", encoding="utf-8") as f:
            test_data_inline = f.read()
    
    try:
        with finetune_app.run():
            combined_result = run_finetune_and_eval_simple.remote(
                base_model_id=BASE_MODEL,
                train_file_path=TRAIN_SET,  # Pass file path
                train_data_inline=train_data_inline,  # Pass inline data
                test_set_path=TEST_SET,
                test_data_inline=test_data_inline,  # Pass inline test data
                num_epochs=FINETUNE_CONFIG["num_epochs"],
                learning_rate=FINETUNE_CONFIG["learning_rate"],
                batch_size=FINETUNE_CONFIG["batch_size"],
                use_lora=FINETUNE_CONFIG["use_lora"],
                lr_scheduler_type=FINETUNE_CONFIG["lr_scheduler_type"],
                warmup_ratio=FINETUNE_CONFIG["warmup_ratio"],
                max_grad_norm=FINETUNE_CONFIG["max_grad_norm"],
                weight_decay=FINETUNE_CONFIG["weight_decay"],
                metric=EVAL_CONFIG["metric"],
                max_length=EVAL_CONFIG["max_length"],
                eval_batch_size=EVAL_CONFIG["batch_size"],
            )
        
        eval_result = combined_result.get("evaluation", {})
        improved_score = eval_result.get("score", 0.0)
        ft_samples = eval_result.get("num_samples", 0)
        
        if ft_samples == 0:
            print(f"❌ Fine-tuned evaluation failed: 0 samples processed")
            results["error"] = "Fine-tuned evaluation processed 0 samples"
            results["combined_result"] = combined_result
            return results
        
        print(f"✅ Fine-Tuned Model Score: {improved_score:.4f}")
        print(f"   Samples processed: {ft_samples}")
        results["combined_result"] = combined_result
        results["fine_tuned_model_evaluation"] = eval_result
        results["improved_score"] = improved_score
        results["fine_tuned_samples"] = ft_samples
        
    except Exception as e:
        print(f"❌ Fine-tuning + evaluation failed: {e}")
        results["error"] = f"Fine-tuning + evaluation failed: {str(e)}"
        import traceback
        traceback.print_exc()
        return results
    
    # STEP 3: Generate Final Comparison
    print("\n3️⃣  FINAL COMPARISON")
    print("-" * 70)
    
    baseline_hash = result_base.get("eval_set_hash", "")
    ft_hash = eval_result.get("eval_set_hash", "")
    
    if baseline_hash == ft_hash:
        print(f"✅ Test set hash verified")
    else:
        print(f"⚠️  Test set hashes don't match!")
    
    # Calculate improvement
    if EVAL_CONFIG["metric"] == "perplexity":
        improvement_delta = baseline_score - improved_score
        improvement_pct = (improvement_delta / baseline_score) * 100 if baseline_score > 0 else 0
        is_improved = improved_score < baseline_score
    else:
        improvement_delta = improved_score - baseline_score
        improvement_pct = (improvement_delta / baseline_score) * 100 if baseline_score > 0 else 0
        is_improved = improved_score > baseline_score
    
    print(f"Baseline Score: {baseline_score:.4f} ({baseline_samples} samples)")
    print(f"Fine-tuned Score: {improved_score:.4f} ({ft_samples} samples)")
    print(f"Delta: {improvement_delta:.4f} ({improvement_pct:.2f}%)")
    print(f"Status: {'✅ IMPROVED' if is_improved else '❌ NO IMPROVEMENT'}")
    
    # Final output (SYNCORA format)
    final_output = {
        "baseline_model": BASE_MODEL,
        "fine_tuned_model": "in-memory (same container)",
        "metric": EVAL_CONFIG["metric"],
        "test_set": TEST_SET,
        "eval_set_hash": baseline_hash,
        "baseline_score": round(baseline_score, 4),
        "improved_score": round(improved_score, 4),
        "improvement_delta": round(improvement_delta, 4),
        "model_weights_hash": eval_result.get("model_weights_hash"),
        "evaluation_code_hash": "placeholder",
        "timestamp": int(time.time()),
        "signature": "placeholder",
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
    output_file = "simple_pipeline_results.json"
    
    try:
        results = run_simple_pipeline()
        
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n💾 Results saved to: {output_file}")
        
        if "error" in results:
            print(f"\n❌ Pipeline failed: {results['error']}")
            exit(1)
        else:
            print("\n" + "=" * 70)
            print("✅ PIPELINE COMPLETE - ALL STEPS SUCCESSFUL")
            print("=" * 70)
            print(f"Duration: {results.get('pipeline_duration_seconds', 0)} seconds")
            exit(0)
        
    except Exception as e:
        with open(output_file, "w") as f:
            json.dump({"error": str(e)}, f, indent=2)
        print(f"\n💾 Results saved to: {output_file}")
        print(f"\n❌ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

