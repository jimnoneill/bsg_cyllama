"""
Generation utilities for BSG CyLlama.

Provides instruction templates and inference functions for
generating summaries from trained models.
"""

import re
import torch
from typing import Tuple, Optional
from transformers import PreTrainedModel, PreTrainedTokenizer

from ..models.prompt_generator import Sbert2Prompt


def create_instruction_prompt(
    abstract_summary: str, 
    short_summary: str, 
    title: str,
    output_order: str = "abstract_first"
) -> str:
    """
    Create instruction-tuned prompt for training.
    
    Supports two output orderings:
        - "title_first": TITLE → SHORT_SUMMARY → ABSTRACT (V2 style)
        - "abstract_first": ABSTRACT → SHORT_SUMMARY → TITLE (V4 style)
    
    Args:
        abstract_summary: The detailed abstract summary
        short_summary: The concise summary
        title: The title
        output_order: Either "title_first" or "abstract_first"
    
    Returns:
        Formatted instruction prompt string
    """
    if output_order == "abstract_first":
        # V4 style: Generate abstract first, title last (gives context for title)
        return f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a scientific research assistant. You must generate exactly three outputs in this precise format:

ABSTRACT: [4-6 sentences, 150-300 words detailed abstract]
SHORT_SUMMARY: [2-3 sentences, 50-100 words concise summary]
TITLE: [5-10 word informative title]

CRITICAL: Use exactly these labels. Generate abstract and summary first, then create a precise title.<|eot_id|><|start_header_id|>user<|end_header_id|>

Generate a comprehensive analysis for the given scientific document.<|eot_id|><|start_header_id|>assistant<|end_header_id|>

ABSTRACT: {abstract_summary}

SHORT_SUMMARY: {short_summary}

TITLE: {title}<|eot_id|>"""
    
    else:  # title_first (V2 style)
        return f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a scientific research assistant. You must generate exactly three outputs in this precise format:

TITLE: [10-15 word informative title]
SHORT_SUMMARY: [2-3 sentences, 50-100 words concise summary]
ABSTRACT: [4-6 sentences, 150-300 words detailed abstract]

CRITICAL: Use exactly these labels. Do not add extra text or formatting. Each section must be substantial and distinct.<|eot_id|><|start_header_id|>user<|end_header_id|>

Generate a comprehensive analysis for the given scientific document.<|eot_id|><|start_header_id|>assistant<|end_header_id|>

TITLE: {title}

SHORT_SUMMARY: {short_summary}

ABSTRACT: {abstract_summary}<|eot_id|>"""


def parse_generated_output(
    text: str, 
    output_order: str = "abstract_first"
) -> Tuple[str, str, str]:
    """
    Parse generated text to extract title, summary, and abstract.
    
    Args:
        text: Raw generated text from the model
        output_order: Expected output order ("abstract_first" or "title_first")
    
    Returns:
        Tuple of (abstract, short_summary, title)
    """
    # Clean up special tokens
    text = text.strip()
    text = re.sub(r'<\|.*?\|>', '', text).strip()
    
    # Default fallbacks
    default_abstract = "This research examines biomedical technologies."
    default_summary = "This study presents novel findings."
    default_title = "Scientific Research Analysis"
    
    if output_order == "abstract_first":
        abstract_match = re.search(
            r'ABSTRACT:\s*(.+?)(?=\n\s*SHORT_SUMMARY:|$)', 
            text, re.DOTALL | re.IGNORECASE
        )
        short_match = re.search(
            r'SHORT_SUMMARY:\s*(.+?)(?=\n\s*TITLE:|$)', 
            text, re.DOTALL | re.IGNORECASE
        )
        title_match = re.search(
            r'TITLE:\s*([^\n]+?)(?=\n|$)', 
            text, re.DOTALL | re.IGNORECASE
        )
    else:  # title_first
        title_match = re.search(
            r'TITLE:\s*([^\n]+?)(?=\n\s*SHORT_SUMMARY:|$)', 
            text, re.DOTALL | re.IGNORECASE
        )
        short_match = re.search(
            r'SHORT_SUMMARY:\s*(.+?)(?=\n\s*ABSTRACT:|$)', 
            text, re.DOTALL | re.IGNORECASE
        )
        abstract_match = re.search(
            r'ABSTRACT:\s*(.+?)(?=\n\s*$|$)', 
            text, re.DOTALL | re.IGNORECASE
        )
    
    abstract = abstract_match.group(1).strip() if abstract_match else default_abstract
    short_summary = short_match.group(1).strip() if short_match else default_summary
    title = title_match.group(1).strip() if title_match else default_title
    
    return abstract, short_summary, title


@torch.no_grad()
def generate_summary(
    sbert_embedding: torch.Tensor,
    model: PreTrainedModel,
    prompt_generator: Sbert2Prompt,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 600,
    min_new_tokens: int = 250,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 50,
    repetition_penalty: float = 1.1,
    output_order: str = "abstract_first"
) -> str:
    """
    Generate a summary from SBERT embedding.
    
    Args:
        sbert_embedding: SBERT embedding tensor [1, dim] or [dim]
        model: Fine-tuned LLM model
        prompt_generator: Trained Sbert2Prompt model
        tokenizer: Model tokenizer
        max_length: Maximum new tokens to generate
        min_new_tokens: Minimum new tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling parameter
        top_k: Top-k sampling parameter
        repetition_penalty: Penalty for repeating tokens
        output_order: Output ordering style
    
    Returns:
        Generated text string
    """
    model.eval()
    prompt_generator.eval()
    
    # Ensure proper shape
    if sbert_embedding.dim() == 1:
        sbert_embedding = sbert_embedding.unsqueeze(0)
    
    # Move to model device
    device = next(model.parameters()).device
    sbert_embedding = sbert_embedding.to(device, dtype=torch.float16)
    
    # Generate soft prompts
    prefix_embeds = prompt_generator(sbert_embedding)
    
    # Create instruction start based on output order
    if output_order == "abstract_first":
        instruction_start = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a scientific research assistant. Generate exactly three outputs in this format:
ABSTRACT: [4-6 sentences, 150-300 words detailed abstract]
SHORT_SUMMARY: [2-3 sentences, 50-100 words concise summary]
TITLE: [5-10 word informative title]

Do not include any other text or formatting.<|eot_id|><|start_header_id|>user<|end_header_id|>

Generate a comprehensive analysis for the given scientific document.<|eot_id|><|start_header_id|>assistant<|end_header_id|>

ABSTRACT:"""
        start_marker = "ABSTRACT:"
    else:
        instruction_start = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a scientific research assistant. Generate exactly three outputs in this format:
TITLE: [10-15 word informative title]
SHORT_SUMMARY: [2-3 sentences, 50-100 words concise summary]
ABSTRACT: [4-6 sentences, 150-300 words detailed abstract]

Do not include any other text or formatting.<|eot_id|><|start_header_id|>user<|end_header_id|>

Generate a comprehensive analysis for the given scientific document.<|eot_id|><|start_header_id|>assistant<|end_header_id|>

TITLE:"""
        start_marker = "TITLE:"
    
    # Tokenize instruction
    instruction_tokens = tokenizer(
        instruction_start, 
        return_tensors="pt", 
        add_special_tokens=False
    )
    instruction_embeds = model.get_input_embeddings()(
        instruction_tokens["input_ids"].to(device)
    )
    
    # Concatenate soft prompts with instruction
    full_inputs_embeds = torch.cat([prefix_embeds, instruction_embeds], dim=1)
    attention_mask = torch.ones(
        (1, full_inputs_embeds.shape[1]), 
        dtype=torch.long, 
        device=device
    )
    
    # Generate with pure sampling (V4 style)
    generated_ids = model.generate(
        inputs_embeds=full_inputs_embeds,
        attention_mask=attention_mask,
        max_new_tokens=max_length,
        min_new_tokens=min_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        no_repeat_ngram_size=4,
        repetition_penalty=repetition_penalty,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    
    # Decode and format output
    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    
    # Extract just the generated content
    if start_marker in generated_text:
        parts = generated_text.split(start_marker)
        return start_marker + parts[-1] if len(parts) > 1 else generated_text
    
    return generated_text


