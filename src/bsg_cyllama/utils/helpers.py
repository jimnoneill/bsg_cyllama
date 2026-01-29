"""
Utility functions for BSG CyLlama.

Provides environment setup, reproducibility, and model loading utilities.
"""

import os
import random
from pathlib import Path
from typing import Tuple, Optional, Dict, Any

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from ..models.prompt_generator import Sbert2Prompt


def setup_environment(
    cuda_visible_devices: str = "0,1",
    enable_tf32: bool = True
) -> None:
    """
    Configure environment for optimal training performance.
    
    Sets environment variables and PyTorch options for:
        - Multi-GPU training
        - Memory optimization
        - TF32 acceleration
    
    Args:
        cuda_visible_devices: Comma-separated GPU indices
        enable_tf32: Whether to enable TF32 for Ampere GPUs
    """
    # GPU configuration
    os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["NCCL_P2P_DISABLE"] = "1"
    os.environ["NCCL_IB_DISABLE"] = "1"
    os.environ["ACCELERATE_DEVICE_PLACEMENT"] = "false"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    
    # TF32 acceleration for Ampere GPUs
    if enable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def seed_everything(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_gpu_memory_info() -> Dict[str, Any]:
    """
    Get current GPU memory usage.
    
    Returns:
        Dictionary with memory info for each GPU
    """
    if not torch.cuda.is_available():
        return {"available": False}
    
    info = {
        "available": True,
        "device_count": torch.cuda.device_count(),
        "devices": []
    }
    
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        allocated = torch.cuda.memory_allocated(i) / (1024**3)
        reserved = torch.cuda.memory_reserved(i) / (1024**3)
        total = props.total_memory / (1024**3)
        
        info["devices"].append({
            "index": i,
            "name": props.name,
            "total_gb": round(total, 2),
            "allocated_gb": round(allocated, 2),
            "reserved_gb": round(reserved, 2),
            "free_gb": round(total - allocated, 2)
        })
    
    return info


def load_trained_model(
    model_dir: str,
    base_model_name: str = "meta-llama/Llama-3.2-1B-Instruct",
    sbert_dim: int = 1024,
    prompt_length: int = 24,
    device: str = "cuda"
) -> Tuple[AutoModelForCausalLM, Sbert2Prompt, AutoTokenizer]:
    """
    Load a trained BSG CyLlama model for inference.
    
    Args:
        model_dir: Directory containing saved model
        base_model_name: HuggingFace identifier for base model
        sbert_dim: SBERT embedding dimension
        prompt_length: Number of soft prompt tokens
        device: Device to load model on
    
    Returns:
        Tuple of (model, prompt_generator, tokenizer)
    
    Example:
        >>> model, prompt_gen, tokenizer = load_trained_model(
        ...     "./scientific_model_v4_clean"
        ... )
        >>> # Now use for inference
    """
    model_path = Path(model_dir)
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path / "model")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    # Load LoRA adapter
    model = PeftModel.from_pretrained(
        base_model,
        model_path / "model",
        torch_dtype=torch.float16
    )
    model.eval()
    
    # Load prompt generator
    llama_hidden_dim = model.config.hidden_size
    prompt_generator = Sbert2Prompt(
        sbert_dim=sbert_dim,
        llama_hidden_dim=llama_hidden_dim,
        prompt_length=prompt_length
    )
    
    prompt_generator.load_state_dict(
        torch.load(
            model_path / "prompt_generator.pt",
            map_location=device,
            weights_only=False
        )
    )
    prompt_generator = prompt_generator.to(device, dtype=torch.float16)
    prompt_generator.eval()
    
    return model, prompt_generator, tokenizer


def format_training_summary(
    epochs_completed: int,
    final_loss: float,
    best_semantic_similarity: float,
    total_time_hours: float,
    trainable_params: int
) -> str:
    """
    Format a training summary for display.
    
    Args:
        epochs_completed: Number of epochs completed
        final_loss: Final training loss
        best_semantic_similarity: Best semantic similarity achieved
        total_time_hours: Total training time in hours
        trainable_params: Number of trainable parameters
    
    Returns:
        Formatted summary string
    """
    return f"""
╔══════════════════════════════════════════════════════════════╗
║                  BSG CyLlama Training Complete               ║
╠══════════════════════════════════════════════════════════════╣
║  Epochs Completed:        {epochs_completed:>6}                           ║
║  Final Loss:              {final_loss:>10.4f}                       ║
║  Best Semantic Similarity: {best_semantic_similarity*100:>6.2f}%                       ║
║  Training Time:           {total_time_hours:>6.2f} hours                    ║
║  Trainable Parameters:    {trainable_params:>12,}                 ║
╚══════════════════════════════════════════════════════════════╝
"""


