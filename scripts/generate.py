#!/usr/bin/env python3
"""
BSG CyLlama Inference Script

Generate scientific summaries from documents using a trained model.

Usage:
    python scripts/generate.py --model-dir ./output/best_model --input "Your scientific text here..."
    python scripts/generate.py --model-dir ./output/best_model --input-file documents.txt
"""

import argparse
import sys
from pathlib import Path

# Add src to path for development
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from sentence_transformers import SentenceTransformer

from bsg_cyllama.utils import load_trained_model, setup_environment
from bsg_cyllama.training.generation import generate_summary, parse_generated_output


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate summaries using trained BSG CyLlama model"
    )
    
    parser.add_argument(
        "--model-dir",
        type=str,
        required=True,
        help="Directory containing trained model"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Input text to summarize"
    )
    parser.add_argument(
        "--input-file",
        type=str,
        default=None,
        help="File containing text to summarize (one document per line)"
    )
    parser.add_argument(
        "--sbert-model",
        type=str,
        default="thenlper/gte-large",
        help="SBERT model for embeddings"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Generation temperature"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=600,
        help="Maximum generation length"
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default=None,
        help="File to write outputs (optional)"
    )
    
    return parser.parse_args()


def summarize_document(
    text: str,
    model,
    prompt_generator,
    tokenizer,
    sbert_model,
    temperature: float = 0.7,
    max_length: int = 600
) -> dict:
    """Generate summary for a single document."""
    
    # Compute SBERT embedding
    embedding = sbert_model.encode(
        [text],
        convert_to_tensor=True,
        device='cuda',
        show_progress_bar=False
    )
    
    # Generate
    generated_text = generate_summary(
        embedding,
        model,
        prompt_generator,
        tokenizer,
        max_length=max_length,
        temperature=temperature
    )
    
    # Parse output
    abstract, short_summary, title = parse_generated_output(generated_text)
    
    return {
        "title": title,
        "short_summary": short_summary,
        "abstract": abstract,
        "raw_output": generated_text
    }


def main():
    args = parse_args()
    
    if not args.input and not args.input_file:
        print("❌ Error: Provide either --input or --input-file")
        sys.exit(1)
    
    print("=" * 70)
    print("🧬 BSG CyLlama: Scientific Summary Generation")
    print("=" * 70)
    
    # Setup
    setup_environment()
    
    # Load SBERT
    print("\n🔄 Loading SBERT model...")
    sbert_model = SentenceTransformer(args.sbert_model)
    sbert_model = sbert_model.to('cuda')
    print(f"✓ SBERT loaded: {args.sbert_model}")
    
    # Load trained model
    print(f"\n🔄 Loading trained model from: {args.model_dir}")
    model, prompt_generator, tokenizer = load_trained_model(
        args.model_dir,
        sbert_dim=sbert_model.get_sentence_embedding_dimension()
    )
    print("✓ Model loaded successfully")
    
    # Get input texts
    if args.input:
        texts = [args.input]
    else:
        with open(args.input_file, 'r') as f:
            texts = [line.strip() for line in f if line.strip()]
    
    print(f"\n📄 Processing {len(texts)} document(s)...\n")
    
    results = []
    for i, text in enumerate(texts):
        print(f"--- Document {i+1}/{len(texts)} ---")
        
        result = summarize_document(
            text,
            model,
            prompt_generator,
            tokenizer,
            sbert_model,
            temperature=args.temperature,
            max_length=args.max_length
        )
        
        print(f"\n📑 TITLE: {result['title']}")
        print(f"\n📝 SHORT SUMMARY:\n{result['short_summary']}")
        print(f"\n📄 ABSTRACT:\n{result['abstract']}")
        print("\n" + "=" * 70 + "\n")
        
        results.append(result)
    
    # Save outputs if requested
    if args.output_file:
        import json
        with open(args.output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"💾 Results saved to: {args.output_file}")


if __name__ == "__main__":
    main()


