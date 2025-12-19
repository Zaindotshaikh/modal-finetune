"""
Model utilities for auto-detecting architecture and target modules
Supports custom user models by automatically detecting their architecture
"""
from typing import List, Optional, Dict, Any
import re


def detect_model_architecture(model_name: str) -> str:
    """
    Detect model architecture from model name/identifier
    
    Returns:
        Architecture type: "llama", "mistral", "qwen", "phi", "gemma", "unknown"
    """
    model_lower = model_name.lower()
    
    # Llama family
    if any(x in model_lower for x in ["llama", "llama-3", "llama-2", "llama-1"]):
        return "llama"
    
    # Mistral family
    if "mistral" in model_lower:
        return "mistral"
    
    # Qwen family
    if "qwen" in model_lower:
        return "qwen"
    
    # Phi family
    if "phi" in model_lower:
        return "phi"
    
    # Gemma family
    if "gemma" in model_lower:
        return "gemma"
    
    # GPT family
    if any(x in model_lower for x in ["gpt", "gpt2", "gpt-neo", "gpt-j"]):
        return "gpt"
    
    # MPT family
    if "mpt" in model_lower:
        return "mpt"
    
    # Unknown - will need to inspect model config
    return "unknown"


def get_target_modules_for_architecture(architecture: str) -> List[str]:
    """
    Get default target modules for LoRA based on architecture
    
    Args:
        architecture: Model architecture type
        
    Returns:
        List of module names to target for LoRA
    """
    # Standard attention modules (most transformer models)
    standard_attention = ["q_proj", "k_proj", "v_proj", "o_proj"]
    
    # MLP modules (varies by architecture)
    architecture_specific = {
        "llama": ["gate_proj", "up_proj", "down_proj"],
        "mistral": ["gate_proj", "up_proj", "down_proj"],
        "qwen": ["gate_proj", "up_proj", "down_proj"],
        "phi": ["gate_proj", "up_proj", "down_proj"],
        "gemma": ["gate_proj", "up_proj", "down_proj"],
        "gpt": ["c_fc", "c_proj"],  # GPT-2 style
        "mpt": ["up_proj", "down_proj"],  # MPT style
        "unknown": ["gate_proj", "up_proj", "down_proj"],  # Default guess
    }
    
    mlp_modules = architecture_specific.get(architecture, architecture_specific["unknown"])
    
    return standard_attention + mlp_modules


def auto_detect_target_modules(
    model_config: Optional[Dict[str, Any]] = None,
    model_name: Optional[str] = None
) -> List[str]:
    """
    Auto-detect target modules for LoRA from model config or name
    
    This function inspects the model to find the right modules to target.
    Works with custom models by examining their architecture.
    
    Args:
        model_config: Model configuration dict (from model.config.to_dict())
        model_name: Model name/identifier (fallback if config not available)
        
    Returns:
        List of module names to target for LoRA
    """
    # If we have model config, inspect it directly
    if model_config:
        architecture_name = model_config.get("architectures", [None])[0] if model_config.get("architectures") else None
        
        if architecture_name:
            # Extract architecture type from class name
            arch_lower = architecture_name.lower()
            if "llama" in arch_lower:
                return get_target_modules_for_architecture("llama")
            elif "mistral" in arch_lower:
                return get_target_modules_for_architecture("mistral")
            elif "qwen" in arch_lower:
                return get_target_modules_for_architecture("qwen")
            elif "phi" in arch_lower:
                return get_target_modules_for_architecture("phi")
            elif "gemma" in arch_lower:
                return get_target_modules_for_architecture("gemma")
            elif "gpt" in arch_lower:
                return get_target_modules_for_architecture("gpt")
            elif "mpt" in arch_lower:
                return get_target_modules_for_architecture("mpt")
        
        # Try to detect from model type
        model_type = model_config.get("model_type", "").lower()
        if model_type:
            return get_target_modules_for_architecture(model_type)
    
    # Fallback: detect from model name
    if model_name:
        architecture = detect_model_architecture(model_name)
        return get_target_modules_for_architecture(architecture)
    
    # Ultimate fallback: standard Llama-style modules (most common)
    return get_target_modules_for_architecture("llama")


def validate_model_for_unsloth(model_name: str) -> tuple:
    """
    Validate if a model is compatible with Unsloth
    
    Unsloth works best with:
    - Llama, Mistral, Qwen, Phi, Gemma families
    - Models with standard transformer architecture
    
    Args:
        model_name: Model identifier
        
    Returns:
        (is_compatible, warning_message)
    """
    architecture = detect_model_architecture(model_name)
    
    # Known compatible architectures
    compatible = ["llama", "mistral", "qwen", "phi", "gemma"]
    
    if architecture in compatible:
        return True, None
    
    if architecture == "unknown":
        return True, (
            f"Model '{model_name}' architecture not recognized. "
            "Will attempt to auto-detect target modules. "
            "If training fails, you may need to specify target_modules manually."
        )
    
    # GPT and MPT might work but with limitations
    if architecture in ["gpt", "mpt"]:
        return True, (
            f"Model '{model_name}' uses {architecture} architecture. "
            "Unsloth support may be limited. Consider using standard Transformers + PEFT instead."
        )
    
    return True, f"Model architecture '{architecture}' detected. Auto-detection will be attempted."


def get_model_info(model_name: str) -> Dict[str, Any]:
    """
    Get information about a model for validation and setup
    
    Returns:
        Dictionary with model information
    """
    architecture = detect_model_architecture(model_name)
    target_modules = get_target_modules_for_architecture(architecture)
    is_compatible, warning = validate_model_for_unsloth(model_name)
    
    return {
        "model_name": model_name,
        "architecture": architecture,
        "target_modules": target_modules,
        "is_compatible": is_compatible,
        "warning": warning,
        "recommended_quantization": "4bit" if architecture in ["llama", "mistral", "qwen"] else "auto",
    }

