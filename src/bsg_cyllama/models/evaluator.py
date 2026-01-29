"""
Semantic Evaluation Module for BSG CyLlama.

Provides evaluation metrics for generated summaries including
semantic similarity and word overlap.
"""

import torch
import numpy as np
from typing import Dict, List, Optional
from sentence_transformers import SentenceTransformer, util


class SemanticEvaluator:
    """
    Evaluates generated summaries against references using semantic metrics.
    
    Computes:
        - Semantic Similarity: Cosine similarity of SBERT embeddings
        - Word Overlap: Jaccard-style word overlap ratio
    
    Args:
        sbert_model: Loaded SentenceTransformer model for computing embeddings
    
    Example:
        >>> from sentence_transformers import SentenceTransformer
        >>> sbert = SentenceTransformer('thenlper/gte-large')
        >>> evaluator = SemanticEvaluator(sbert)
        >>> scores = evaluator.evaluate_batch(
        ...     generated=["Summary of the research..."],
        ...     references=["Original summary..."]
        ... )
        >>> print(f"Semantic Similarity: {scores['semantic_similarity']:.4f}")
    """
    
    def __init__(self, sbert_model: SentenceTransformer):
        self.sbert_model = sbert_model
    
    def evaluate_batch(
        self, 
        generated_summaries: List[str], 
        reference_summaries: List[str]
    ) -> Dict[str, float]:
        """
        Evaluate a batch of generated summaries against references.
        
        Args:
            generated_summaries: List of generated summary texts
            reference_summaries: List of reference summary texts
        
        Returns:
            Dictionary containing:
                - semantic_similarity: Average cosine similarity (0-1)
                - word_overlap: Average word overlap ratio (0-1)
        """
        if not generated_summaries or not reference_summaries:
            return {"semantic_similarity": 0.0, "word_overlap": 0.0}
        
        # Compute SBERT embeddings
        gen_embeddings = self.sbert_model.encode(
            generated_summaries, 
            convert_to_tensor=True,
            show_progress_bar=False
        )
        ref_embeddings = self.sbert_model.encode(
            reference_summaries, 
            convert_to_tensor=True,
            show_progress_bar=False
        )
        
        # Compute pairwise cosine similarities
        similarities = util.pytorch_cos_sim(gen_embeddings, ref_embeddings)
        
        # Take diagonal (matching pairs) and compute mean
        semantic_similarity = torch.diag(similarities).mean().item()
        
        # Compute word overlap scores
        overlap_scores = []
        for gen, ref in zip(generated_summaries, reference_summaries):
            gen_words = set(gen.lower().split())
            ref_words = set(ref.lower().split())
            if ref_words:
                overlap = len(gen_words.intersection(ref_words)) / len(ref_words)
                overlap_scores.append(overlap)
        
        word_overlap = np.mean(overlap_scores) if overlap_scores else 0.0
        
        return {
            "semantic_similarity": semantic_similarity,
            "word_overlap": float(word_overlap)
        }
    
    def evaluate_single(
        self, 
        generated: str, 
        reference: str
    ) -> Dict[str, float]:
        """
        Evaluate a single generated summary against reference.
        
        Args:
            generated: Generated summary text
            reference: Reference summary text
        
        Returns:
            Dictionary with semantic_similarity and word_overlap scores
        """
        return self.evaluate_batch([generated], [reference])
    
    def compute_topic_consistency(
        self,
        generated_abstract: str,
        source_document: str
    ) -> float:
        """
        Compute topic consistency between generated abstract and source.
        
        Measures how well the generated content stays on topic with
        the original source document.
        
        Args:
            generated_abstract: The generated abstract text
            source_document: The original source document
        
        Returns:
            Topic consistency score (0-1)
        """
        if not generated_abstract or not source_document:
            return 0.0
        
        gen_emb = self.sbert_model.encode(
            [generated_abstract], 
            convert_to_tensor=True,
            show_progress_bar=False
        )
        src_emb = self.sbert_model.encode(
            [source_document[:5000]],  # Truncate very long docs
            convert_to_tensor=True,
            show_progress_bar=False
        )
        
        similarity = util.pytorch_cos_sim(gen_emb, src_emb)
        return similarity[0][0].item()


