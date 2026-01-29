"""
Prompt Generator Module for BSG CyLlama.

Implements the Sbert2Prompt architecture that projects SBERT embeddings
into the LLM's embedding space as soft prompts.
"""

import torch
import torch.nn as nn
from typing import Optional


class Sbert2Prompt(nn.Module):
    """
    Projects SBERT embeddings to LLM soft prompt embeddings.
    
    This module takes sentence embeddings from SBERT and projects them
    into a sequence of soft prompt tokens that can be prepended to the
    LLM input, enabling embedding-conditioned generation.
    
    Architecture:
        SBERT (1024d) -> Linear -> GELU -> Dropout -> Linear -> Reshape
        Output: (batch, prompt_length, llama_hidden_dim)
    
    Args:
        sbert_dim: Dimension of SBERT embeddings (default: 1024 for gte-large)
        llama_hidden_dim: Hidden dimension of the LLM (default: 2048 for Llama-3.2-1B)
        prompt_length: Number of soft prompt tokens to generate (default: 24)
    
    Example:
        >>> prompt_gen = Sbert2Prompt(1024, 2048, prompt_length=24)
        >>> sbert_embedding = torch.randn(4, 1024)  # batch of 4
        >>> soft_prompts = prompt_gen(sbert_embedding)
        >>> soft_prompts.shape
        torch.Size([4, 24, 2048])
    """
    
    def __init__(
        self, 
        sbert_dim: int = 1024, 
        llama_hidden_dim: int = 2048, 
        prompt_length: int = 24,
        dropout: float = 0.1
    ):
        super().__init__()
        self.prompt_length = prompt_length
        self.llama_hidden_dim = llama_hidden_dim
        self.sbert_dim = sbert_dim
        
        # Two-layer projection network
        self.projection = nn.Sequential(
            nn.Linear(sbert_dim, llama_hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(llama_hidden_dim * 2, llama_hidden_dim * prompt_length)
        )
        
        # Initialize weights for stable training
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with small values for stable training."""
        for module in self.projection:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.1)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, sbert_emb: torch.Tensor) -> torch.Tensor:
        """
        Project SBERT embeddings to soft prompt tokens.
        
        Args:
            sbert_emb: SBERT embeddings of shape (batch_size, sbert_dim)
        
        Returns:
            Soft prompt embeddings of shape (batch_size, prompt_length, llama_hidden_dim)
        """
        batch_size = sbert_emb.size(0)
        
        # Project to (batch, prompt_length * llama_hidden_dim)
        projected = self.projection(sbert_emb)
        
        # Reshape to (batch, prompt_length, llama_hidden_dim)
        return projected.view(batch_size, self.prompt_length, self.llama_hidden_dim)
    
    def get_num_params(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def __repr__(self) -> str:
        return (
            f"Sbert2Prompt(\n"
            f"  sbert_dim={self.sbert_dim},\n"
            f"  llama_hidden_dim={self.llama_hidden_dim},\n"
            f"  prompt_length={self.prompt_length},\n"
            f"  trainable_params={self.get_num_params():,}\n"
            f")"
        )


