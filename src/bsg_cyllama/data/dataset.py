"""
Dataset Module for BSG CyLlama.

Provides PyTorch Dataset implementation for scientific summarization
training with embedding precomputation and caching.
"""

import torch
from torch.utils.data import Dataset
from typing import Tuple, List, Optional
import pandas as pd
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

from .embedding_cache import EmbeddingCache


class ScientificSummarizationDataset(Dataset):
    """
    PyTorch Dataset for scientific summarization training.
    
    Handles SBERT embedding computation with caching and provides
    (embedding, abstract, short_summary, title) tuples for training.
    
    Args:
        data_df: DataFrame with columns: AbstractSummary, ShortSummary, 
                 Title, ConcatenatedAbstracts, TopKeywords
        sbert_model: Loaded SentenceTransformer model
        cache: EmbeddingCache instance for storing computed embeddings
        split_name: Name of split (e.g., "train", "validation") for logging
        use_keywords: Whether to include keywords in embedding computation
        max_keywords: Maximum number of keywords to include
        verbose: Whether to show progress bars
    
    Example:
        >>> sbert = SentenceTransformer('thenlper/gte-large')
        >>> cache = EmbeddingCache('./cache', 'thenlper/gte-large')
        >>> dataset = ScientificSummarizationDataset(df, sbert, cache, "train")
        >>> embedding, abstract, short, title = dataset[0]
    """
    
    def __init__(
        self,
        data_df: pd.DataFrame,
        sbert_model: SentenceTransformer,
        cache: EmbeddingCache,
        split_name: str = "",
        use_keywords: bool = False,
        max_keywords: int = 30,
        verbose: bool = True
    ):
        self.data_df = data_df.reset_index(drop=True)
        self.sbert_model = sbert_model
        self.cache = cache
        self.split_name = split_name
        self.use_keywords = use_keywords
        self.max_keywords = max_keywords
        self.verbose = verbose
        
        if verbose:
            keyword_status = "WITH" if use_keywords else "NO"
            print(f"📊 Creating {split_name} dataset with {len(data_df)} samples "
                  f"({keyword_status} keywords in embeddings)")
        
        # Precompute embeddings
        self._precompute_embeddings()
    
    def __len__(self) -> int:
        return len(self.data_df)
    
    def _get_document_text(self, sample: pd.Series) -> str:
        """Get the text to embed for a sample."""
        document_text = sample["ConcatenatedAbstracts"]
        
        if self.use_keywords:
            keywords = sample.get("TopKeywords", "")
            if keywords:
                # Take top N keywords
                keyword_list = keywords.split(";")[:self.max_keywords]
                keywords_str = "; ".join(keyword_list)
                document_text = f"{document_text}\n\nKey Topics: {keywords_str}"
        
        return document_text
    
    def _precompute_embeddings(self) -> None:
        """Precompute and cache embeddings for all samples."""
        if self.verbose:
            print(f"🔄 Precomputing embeddings for {self.split_name} split...")
        
        missing_embeddings = []
        
        # Find samples that need embedding computation
        iterator = range(len(self.data_df))
        if self.verbose:
            iterator = tqdm(iterator, desc="Checking cache")
        
        for idx in iterator:
            sample = self.data_df.iloc[idx]
            document_text = self._get_document_text(sample)
            
            if not self.cache.has_embedding(document_text):
                missing_embeddings.append((idx, document_text))
        
        # Compute missing embeddings
        if missing_embeddings:
            if self.verbose:
                print(f"🧮 Computing {len(missing_embeddings)} missing embeddings...")
            
            batch_size = 16
            iterator = range(0, len(missing_embeddings), batch_size)
            if self.verbose:
                iterator = tqdm(iterator, desc="Computing embeddings")
            
            for i in iterator:
                batch = missing_embeddings[i:i+batch_size]
                for idx, text in batch:
                    try:
                        embedding = self._compute_robust_embedding(text)
                        self.cache.save_embedding(text, embedding)
                    except Exception as e:
                        if self.verbose:
                            print(f"⚠️  Error computing embedding for idx {idx}: {e}")
                
                # Clear GPU cache periodically
                torch.cuda.empty_cache()
        
        if self.verbose:
            print(f"✓ All embeddings ready for {self.split_name} split")
    
    def _compute_robust_embedding(self, text: str) -> torch.Tensor:
        """
        Compute embedding with chunking for long documents.
        
        Uses overlapping chunks with weighted averaging for documents
        that exceed the SBERT token limit (512 tokens).
        
        Args:
            text: Document text to embed
        
        Returns:
            Embedding tensor of shape (embedding_dim,)
        """
        # Tokenize to check length
        tokenized = self.sbert_model.tokenizer.encode(
            text, add_special_tokens=False
        )
        total_tokens = len(tokenized)
        
        # Short documents: direct encoding
        if total_tokens <= 512:
            embedding = self.sbert_model.encode(
                [text], 
                convert_to_tensor=True, 
                device='cuda',
                show_progress_bar=False
            )
            return embedding.squeeze(0).cpu()
        
        # Long documents: chunk and average
        chunks = []
        chunk_lengths = []
        
        # Use overlapping chunks (stride of 400 with window of 512)
        for i in range(0, total_tokens, 400):
            chunk_token_ids = tokenized[i:i + 512]
            chunk_text = self.sbert_model.tokenizer.decode(
                chunk_token_ids, skip_special_tokens=True
            )
            chunks.append(chunk_text)
            chunk_lengths.append(len(chunk_token_ids))
        
        # Encode chunks in batches
        chunk_embeddings_list = []
        chunk_batch_size = 8
        
        for i in range(0, len(chunks), chunk_batch_size):
            batch_chunks = chunks[i:i+chunk_batch_size]
            batch_embeds = self.sbert_model.encode(
                batch_chunks, 
                convert_to_tensor=True, 
                device='cuda',
                show_progress_bar=False
            )
            chunk_embeddings_list.append(batch_embeds)
        
        chunk_embeddings = torch.cat(chunk_embeddings_list, dim=0)
        
        # Weighted average by chunk length
        chunk_lengths_tensor = torch.tensor(
            chunk_lengths, 
            dtype=torch.float32, 
            device=chunk_embeddings.device
        )
        weighted_sum = (chunk_embeddings.T * chunk_lengths_tensor).T.sum(dim=0)
        total_length = chunk_lengths_tensor.sum()
        embedding = weighted_sum / total_length
        
        return embedding.cpu()
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str, str, str]:
        """
        Get a training sample.
        
        Args:
            idx: Sample index
        
        Returns:
            Tuple of (embedding, abstract_summary, short_summary, title)
        """
        sample = self.data_df.iloc[idx]
        document_text = self._get_document_text(sample)
        
        # Get from cache (should always hit after precomputation)
        embedding = self.cache.get_embedding(document_text)
        
        if embedding is None:
            # Fallback: compute on the fly
            embedding = self._compute_robust_embedding(document_text)
            self.cache.save_embedding(document_text, embedding)
        
        return (
            embedding,
            sample["AbstractSummary"],
            sample["ShortSummary"],
            sample["Title"]
        )


def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    sbert_model: SentenceTransformer,
    cache: EmbeddingCache,
    batch_size: int = 2,
    use_keywords: bool = False,
    num_workers: int = 0
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Create train and validation DataLoaders.
    
    Args:
        train_df: Training data DataFrame
        val_df: Validation data DataFrame
        sbert_model: SBERT model for embeddings
        cache: Embedding cache
        batch_size: Batch size for both loaders
        use_keywords: Whether to include keywords in embeddings
        num_workers: Number of data loading workers
    
    Returns:
        Tuple of (train_loader, val_loader)
    """
    from torch.utils.data import DataLoader
    
    train_dataset = ScientificSummarizationDataset(
        train_df, sbert_model, cache, "train", 
        use_keywords=use_keywords
    )
    val_dataset = ScientificSummarizationDataset(
        val_df, sbert_model, cache, "validation",
        use_keywords=use_keywords
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


