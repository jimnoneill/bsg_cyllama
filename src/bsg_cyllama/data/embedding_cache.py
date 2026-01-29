"""
Embedding Cache for BSG CyLlama.

Provides disk-based caching of SBERT embeddings to avoid
recomputing embeddings across training runs.
"""

import hashlib
import json
from pathlib import Path
from typing import Optional, Dict, Any
import torch


class EmbeddingCache:
    """
    Disk-based cache for SBERT embeddings.
    
    Stores embeddings as .pt files indexed by content hash,
    enabling fast resume of training without recomputing embeddings.
    
    Args:
        cache_dir: Directory to store cached embeddings
        sbert_model_name: Name of SBERT model (for cache validation)
    
    Example:
        >>> cache = EmbeddingCache("./embedding_cache", "thenlper/gte-large")
        >>> embedding = cache.get_embedding("Some document text...")
        >>> if embedding is None:
        ...     embedding = compute_embedding("Some document text...")
        ...     cache.save_embedding("Some document text...", embedding)
    """
    
    def __init__(self, cache_dir: str, sbert_model_name: str):
        self.cache_dir = Path(cache_dir)
        self.sbert_model_name = sbert_model_name
        self.cache_info_file = self.cache_dir / "cache_info.json"
        
        # Ensure cache directory exists
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.load_cache_info()
    
    def load_cache_info(self) -> None:
        """Load cache metadata from disk."""
        if self.cache_info_file.exists():
            try:
                with open(self.cache_info_file, 'r') as f:
                    self.cache_info = json.load(f)
            except (json.JSONDecodeError, IOError):
                self.cache_info = {
                    "model": self.sbert_model_name, 
                    "embeddings": {}
                }
        else:
            self.cache_info = {
                "model": self.sbert_model_name, 
                "embeddings": {}
            }
    
    def save_cache_info(self) -> None:
        """Persist cache metadata to disk."""
        try:
            with open(self.cache_info_file, 'w') as f:
                json.dump(self.cache_info, f, indent=2)
        except IOError:
            pass  # Silently fail on write errors
    
    def get_cache_key(self, text: str) -> str:
        """Generate a unique cache key from text content."""
        return hashlib.md5(text.encode('utf-8')).hexdigest()
    
    def get_embedding(self, text: str) -> Optional[torch.Tensor]:
        """
        Retrieve a cached embedding.
        
        Args:
            text: The source text for the embedding
        
        Returns:
            Cached embedding tensor, or None if not found
        """
        cache_key = self.get_cache_key(text)
        cache_file = self.cache_dir / f"{cache_key}.pt"
        
        if cache_file.exists():
            try:
                return torch.load(
                    cache_file, 
                    map_location='cpu', 
                    weights_only=False
                )
            except (IOError, RuntimeError):
                return None
        
        return None
    
    def save_embedding(self, text: str, embedding: torch.Tensor) -> bool:
        """
        Save an embedding to the cache.
        
        Args:
            text: The source text for the embedding
            embedding: The embedding tensor to cache
        
        Returns:
            True if saved successfully, False otherwise
        """
        try:
            cache_key = self.get_cache_key(text)
            cache_file = self.cache_dir / f"{cache_key}.pt"
            
            # Save embedding as CPU tensor
            torch.save(embedding.cpu(), cache_file)
            
            # Update cache info
            self.cache_info["embeddings"][cache_key] = True
            
            return True
        except (IOError, RuntimeError):
            return False
    
    def has_embedding(self, text: str) -> bool:
        """Check if an embedding exists in cache."""
        cache_key = self.get_cache_key(text)
        cache_file = self.cache_dir / f"{cache_key}.pt"
        return cache_file.exists()
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        cache_files = list(self.cache_dir.glob("*.pt"))
        total_size = sum(f.stat().st_size for f in cache_files)
        
        return {
            "num_embeddings": len(cache_files),
            "total_size_mb": total_size / (1024 * 1024),
            "cache_dir": str(self.cache_dir),
            "model": self.sbert_model_name
        }
    
    def clear(self) -> int:
        """
        Clear all cached embeddings.
        
        Returns:
            Number of embeddings deleted
        """
        cache_files = list(self.cache_dir.glob("*.pt"))
        count = 0
        
        for f in cache_files:
            try:
                f.unlink()
                count += 1
            except IOError:
                pass
        
        self.cache_info = {
            "model": self.sbert_model_name, 
            "embeddings": {}
        }
        self.save_cache_info()
        
        return count


