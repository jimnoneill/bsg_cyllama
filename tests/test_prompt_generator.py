"""Tests for prompt generator module."""

import pytest
import torch
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from bsg_cyllama.models.prompt_generator import Sbert2Prompt


def test_prompt_generator_output_shape():
    """Test that prompt generator outputs correct shape."""
    sbert_dim = 1024
    llama_dim = 2048
    prompt_length = 24
    batch_size = 4
    
    model = Sbert2Prompt(sbert_dim, llama_dim, prompt_length)
    
    input_emb = torch.randn(batch_size, sbert_dim)
    output = model(input_emb)
    
    assert output.shape == (batch_size, prompt_length, llama_dim)


def test_prompt_generator_param_count():
    """Test parameter counting."""
    model = Sbert2Prompt(1024, 2048, 24)
    num_params = model.get_num_params()
    
    # Should have significant number of parameters
    assert num_params > 1_000_000


def test_prompt_generator_repr():
    """Test string representation."""
    model = Sbert2Prompt(1024, 2048, 24)
    repr_str = repr(model)
    
    assert "Sbert2Prompt" in repr_str
    assert "1024" in repr_str
    assert "2048" in repr_str

