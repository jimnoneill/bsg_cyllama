"""
Configuration module for BSG CyLlama training.

Provides centralized configuration with sensible defaults
based on V2/V4 training results.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
import yaml


@dataclass
class Config:
    """
    Training configuration for BSG CyLlama.
    
    Attributes:
        model_name: HuggingFace model identifier for base LLM
        sbert_model_name: Sentence transformer model for embeddings
        batch_size: Training batch size per GPU
        gradient_accumulation_steps: Steps before optimizer update
        epochs: Number of training epochs
        learning_rate: Initial learning rate
        lora_rank: LoRA adapter rank
        lora_alpha: LoRA alpha scaling factor
    """
    
    # Model Configuration
    model_name: str = "meta-llama/Llama-3.2-1B-Instruct"
    sbert_model_name: str = "thenlper/gte-large"
    
    # Data Paths (override these for your setup)
    training_targets_file: str = ""
    source_data_file: str = ""
    output_dir: str = "./output"
    cache_dir: str = "./embedding_cache"
    
    # Training Hyperparameters
    batch_size: int = 2
    gradient_accumulation_steps: int = 8
    epochs: int = 20
    warmup_ratio: float = 0.1
    weight_decay: float = 0.06
    max_grad_norm: float = 5.0
    
    # Learning Rate Schedule
    learning_rate: float = 8e-5
    fine_tune_lr: float = 3e-5
    final_lr: float = 1.2e-5
    
    # Phase Transition Thresholds
    breakthrough_threshold: float = 1.1
    convergence_threshold: float = 0.95
    
    # LoRA Configuration
    lora_rank: int = 128
    lora_alpha: int = 256
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "v_proj", "k_proj", "o_proj", 
        "gate_proj", "up_proj", "down_proj"
    ])
    
    # Prompt Generator
    prompt_length: int = 24
    
    # Sequence Lengths
    max_length_summary: int = 640
    max_length_generation: int = 600
    
    # Optimizer
    beta1: float = 0.9
    beta2: float = 0.98
    
    # Early Stopping
    early_stopping_patience: int = 12
    early_stopping_min_delta: float = 0.0008
    
    # Evaluation
    eval_steps: List[float] = field(default_factory=lambda: [
        0.03, 0.06, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 
        0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 
        0.8, 0.85, 0.9, 0.95, 1.0
    ])
    eval_samples: int = 25
    
    # Data Validation
    min_summary_length: int = 30
    max_summary_length: int = 1200
    
    # Generation Parameters (V4 style - pure sampling)
    generation_temperature: float = 0.7
    generation_top_p: float = 0.9
    generation_top_k: int = 50
    generation_repetition_penalty: float = 1.1
    generation_min_new_tokens: int = 250
    generation_no_repeat_ngram_size: int = 4
    
    # GPU Memory
    max_memory_gpu0: str = "10GB"
    max_memory_gpu1: str = "22GB"
    
    # Feature Flags
    use_keywords: bool = False  # V2/V4 style - no keywords in embeddings
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> "Config":
        """Load configuration from YAML file."""
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls(**config_dict)
    
    def to_yaml(self, yaml_path: str) -> None:
        """Save configuration to YAML file."""
        import dataclasses
        config_dict = dataclasses.asdict(self)
        with open(yaml_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)
    
    def __post_init__(self):
        """Ensure directories exist."""
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        Path(self.cache_dir).mkdir(parents=True, exist_ok=True)


