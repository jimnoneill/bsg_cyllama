#!/usr/bin/env python3
"""
BSG CyLlama Evaluation Script

Evaluate a trained model on a held-out test set.

Usage:
    python scripts/evaluate.py --model-dir ./output/best_model --test-data test.tsv --source-data source.tsv
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

from bsg_cyllama.utils import load_trained_model, setup_environment
from bsg_cyllama.models import SemanticEvaluator
from bsg_cyllama.data import load_and_validate_data
from bsg_cyllama.training.generation import generate_summary, parse_generated_output


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate BSG CyLlama model")
    
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--test-data", type=str, required=True)
    parser.add_argument("--source-data", type=str, required=True)
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--output-file", type=str, default=None)
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("=" * 70)
    print("🧬 BSG CyLlama: Model Evaluation")
    print("=" * 70)
    
    setup_environment()
    
    # Load SBERT
    print("\n🔄 Loading SBERT model...")
    sbert_model = SentenceTransformer("thenlper/gte-large")
    sbert_model = sbert_model.to('cuda')
    
    # Load model
    print(f"\n🔄 Loading model from: {args.model_dir}")
    model, prompt_generator, tokenizer = load_trained_model(
        args.model_dir,
        sbert_dim=sbert_model.get_sentence_embedding_dimension()
    )
    
    # Load test data
    print("\n📊 Loading test data...")
    test_df = load_and_validate_data(
        args.test_data,
        args.source_data,
        verbose=True
    )
    
    # Initialize evaluator
    evaluator = SemanticEvaluator(sbert_model)
    
    # Evaluate
    print(f"\n🔍 Evaluating on {min(args.num_samples, len(test_df))} samples...")
    
    generated_abstracts = []
    reference_abstracts = []
    
    for idx in tqdm(range(min(args.num_samples, len(test_df)))):
        sample = test_df.iloc[idx]
        
        # Get embedding
        embedding = sbert_model.encode(
            [sample['ConcatenatedAbstracts']],
            convert_to_tensor=True,
            device='cuda',
            show_progress_bar=False
        )
        
        # Generate
        try:
            output = generate_summary(
                embedding, model, prompt_generator, tokenizer
            )
            abstract, _, _ = parse_generated_output(output)
            generated_abstracts.append(abstract)
        except Exception as e:
            generated_abstracts.append("Error generating summary")
        
        reference_abstracts.append(sample['AbstractSummary'])
    
    # Compute metrics
    scores = evaluator.evaluate_batch(generated_abstracts, reference_abstracts)
    
    print("\n" + "=" * 70)
    print("📊 EVALUATION RESULTS")
    print("=" * 70)
    print(f"  Semantic Similarity: {scores['semantic_similarity']*100:.2f}%")
    print(f"  Word Overlap:        {scores['word_overlap']*100:.2f}%")
    print("=" * 70)
    
    if args.output_file:
        import json
        with open(args.output_file, 'w') as f:
            json.dump({
                'semantic_similarity': scores['semantic_similarity'],
                'word_overlap': scores['word_overlap'],
                'num_samples': len(generated_abstracts)
            }, f, indent=2)
        print(f"💾 Results saved to: {args.output_file}")


if __name__ == "__main__":
    main()

