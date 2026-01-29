#!/usr/bin/env python3
"""
BSG CyLlama Training Script

Main entry point for training the BSG CyLlama model.

Usage:
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --training-data /path/to/training.tsv --source-data /path/to/source.tsv
"""

import argparse
import sys
from pathlib import Path

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from sentence_transformers import SentenceTransformer

from bsg_cyllama import Config
from bsg_cyllama.data import (
    load_and_validate_data,
    EmbeddingCache,
    ScientificSummarizationDataset,
)
from bsg_cyllama.data.dataset import create_dataloaders
from bsg_cyllama.models import SemanticEvaluator
from bsg_cyllama.training import Trainer
from bsg_cyllama.utils import setup_environment, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train BSG CyLlama scientific summarization model"
    )
    
    # Config file
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file"
    )
    
    # Data paths (override config)
    parser.add_argument(
        "--training-data",
        type=str,
        default=None,
        help="Path to training targets TSV"
    )
    parser.add_argument(
        "--source-data",
        type=str,
        default=None,
        help="Path to source documents TSV"
    )
    
    # Output
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./output",
        help="Output directory for models and checkpoints"
    )
    
    # Training overrides
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Training batch size"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Initial learning rate"
    )
    parser.add_argument(
        "--lora-rank",
        type=int,
        default=None,
        help="LoRA adapter rank"
    )
    
    # Flags
    parser.add_argument(
        "--use-keywords",
        action="store_true",
        help="Include keywords in embeddings"
    )
    parser.add_argument(
        "--no-early-stopping",
        action="store_true",
        help="Disable early stopping"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("=" * 70)
    print("🧬 BSG CyLlama: Biomedical Summary Generation Training")
    print("=" * 70)
    
    # Setup environment
    setup_environment()
    seed_everything(args.seed)
    
    # Load or create config
    if args.config:
        config = Config.from_yaml(args.config)
        print(f"📋 Loaded config from: {args.config}")
    else:
        config = Config()
        print("📋 Using default configuration")
    
    # Override config with command line arguments
    if args.training_data:
        config.training_targets_file = args.training_data
    if args.source_data:
        config.source_data_file = args.source_data
    if args.output_dir:
        config.output_dir = args.output_dir
    if args.epochs:
        config.epochs = args.epochs
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.learning_rate:
        config.learning_rate = args.learning_rate
    if args.lora_rank:
        config.lora_rank = args.lora_rank
    if args.use_keywords:
        config.use_keywords = True
    if args.no_early_stopping:
        config.early_stopping_patience = 999
    
    # Validate required paths
    if not config.training_targets_file or not config.source_data_file:
        print("❌ Error: --training-data and --source-data are required")
        print("   Or provide them in a config file with --config")
        sys.exit(1)
    
    # Load and validate data
    print("\n📊 Loading and validating data...")
    validated_df = load_and_validate_data(
        config.training_targets_file,
        config.source_data_file,
        min_summary_length=config.min_summary_length
    )
    print(f"✓ Using {len(validated_df)} validated samples")
    
    # Initialize SBERT
    print("\n🔄 Loading SBERT model...")
    sbert_model = SentenceTransformer(config.sbert_model_name)
    sbert_model = sbert_model.to('cuda')
    sbert_dim = sbert_model.get_sentence_embedding_dimension()
    print(f"✓ SBERT loaded: {config.sbert_model_name} ({sbert_dim}d)")
    
    # Setup embedding cache
    embedding_cache = EmbeddingCache(
        config.cache_dir,
        config.sbert_model_name
    )
    
    # Split data
    split_idx = int(0.9 * len(validated_df))
    train_df = validated_df.iloc[:split_idx].reset_index(drop=True)
    val_df = validated_df.iloc[split_idx:].reset_index(drop=True)
    print(f"✓ Train: {len(train_df)} samples, Val: {len(val_df)} samples")
    
    # Create dataloaders
    train_loader, val_loader = create_dataloaders(
        train_df, val_df, sbert_model, embedding_cache,
        batch_size=config.batch_size,
        use_keywords=config.use_keywords
    )
    
    # Initialize evaluator
    evaluator = SemanticEvaluator(sbert_model)
    
    # Initialize trainer
    print("\n🧠 Initializing trainer...")
    trainer = Trainer(config, train_loader, val_loader, evaluator)
    trainer.setup(sbert_embedding_dim=sbert_dim)
    
    # Train
    print("\n🚀 Starting training...")
    trained_model, trained_prompt_gen = trainer.train()
    
    # Save final model
    final_save_dir = Path(config.output_dir) / "final_model"
    trainer.save_final(str(final_save_dir))
    
    print("\n" + "=" * 70)
    print("🎉 Training completed!")
    print(f"📁 Best model saved to: {trainer.best_model_path}")
    print(f"📁 Final model saved to: {final_save_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()


