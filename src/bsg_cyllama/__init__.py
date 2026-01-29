"""
BSG CyLlama: Biomedical Summary Generation through Cyclical Llama

A novel approach to corpus-level summarization using cyclical embedding
averaging with SBERT embeddings and Llama fine-tuning.

Author: Jamey O'Neill
License: Llama 3.2 Community License
"""

__version__ = "1.0.0"
__author__ = "Jamey O'Neill"

from .config import Config
from .models.prompt_generator import Sbert2Prompt
from .models.evaluator import SemanticEvaluator
from .data.dataset import ScientificSummarizationDataset
from .data.embedding_cache import EmbeddingCache

__all__ = [
    "Config",
    "Sbert2Prompt", 
    "SemanticEvaluator",
    "ScientificSummarizationDataset",
    "EmbeddingCache",
]


