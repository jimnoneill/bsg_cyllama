"""Tests for configuration module."""

import pytest
import tempfile
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from bsg_cyllama.config import Config


def test_config_defaults():
    """Test default configuration values."""
    config = Config()
    
    assert config.model_name == "meta-llama/Llama-3.2-1B-Instruct"
    assert config.sbert_model_name == "thenlper/gte-large"
    assert config.batch_size == 2
    assert config.epochs == 20
    assert config.lora_rank == 128


def test_config_yaml_roundtrip():
    """Test saving and loading config from YAML."""
    config = Config(epochs=30, batch_size=4)
    
    with tempfile.NamedTemporaryFile(suffix=".yaml", delete=False) as f:
        config.to_yaml(f.name)
        loaded = Config.from_yaml(f.name)
    
    assert loaded.epochs == 30
    assert loaded.batch_size == 4


def test_config_directories_created():
    """Test that output directories are created."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config = Config(
            output_dir=f"{tmpdir}/output",
            cache_dir=f"{tmpdir}/cache"
        )
        
        assert Path(config.output_dir).exists()
        assert Path(config.cache_dir).exists()

