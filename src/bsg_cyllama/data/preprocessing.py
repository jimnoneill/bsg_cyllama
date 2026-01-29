"""
Text preprocessing utilities for BSG CyLlama.

Handles Unicode normalization, character cleaning, and data validation
for scientific text processing.
"""

import re
import unicodedata
from collections import Counter
from typing import Optional, List
import pandas as pd
from tqdm import tqdm


def remove_quotes(text: str) -> str:
    """Remove surrounding quotes from text."""
    if text.startswith("'") and text.endswith("'"):
        return text[1:-1]
    elif text.startswith('"') and text.endswith('"'):
        return text[1:-1]
    return text


def normalize_characters(text: str) -> str:
    """
    Normalize Unicode characters to standard ASCII equivalents.
    
    Handles:
        - Greek characters (preserved with NFC normalization)
        - Various whitespace characters → standard space
        - Curly quotes → straight quotes
        - Various dashes → standard hyphen
        - Superscripts/subscripts → normal numbers
    
    Args:
        text: Input text to normalize
    
    Returns:
        Normalized text string
    """
    if not isinstance(text, str):
        return str(text)
    
    # Normalize Greek characters (preserve them but standardize encoding)
    greek_chars = [
        'α', 'β', 'γ', 'δ', 'ε', 'ζ', 'η', 'θ', 'ι', 'κ', 'λ', 'μ', 
        'ν', 'ξ', 'ο', 'π', 'ρ', 'ς', 'σ', 'τ', 'υ', 'φ', 'χ', 'ψ', 'ω',
        'Α', 'Β', 'Γ', 'Δ', 'Ε', 'Ζ', 'Η', 'Θ', 'Ι', 'Κ', 'Λ', 'Μ', 
        'Ν', 'Ξ', 'Ο', 'Π', 'Ρ', 'Σ', 'Τ', 'Υ', 'Φ', 'Χ', 'Ψ', 'Ω'
    ]
    for char in greek_chars:
        text = text.replace(char, unicodedata.normalize('NFC', char))
    
    # Normalize various whitespace to standard space
    space_chars = [
        '\xa0', '\u2000', '\u2001', '\u2002', '\u2003', '\u2004', 
        '\u2005', '\u2006', '\u2007', '\u2008', '\u2009', '\u200a', 
        '\u202f', '\u205f', '\u3000'
    ]
    for space in space_chars:
        text = text.replace(space, ' ')
    
    # Normalize single quotes
    single_quotes = [''', ''', '‛', '′', '‹', '›', '‚', '‟']
    for quote in single_quotes:
        text = text.replace(quote, "'")
    
    # Normalize double quotes
    double_quotes = ['"', '"', '„', '‟', '«', '»', '〝', '〞', '〟', '＂']
    for quote in double_quotes:
        text = text.replace(quote, '"')
    
    # Final NFKD normalization
    text = unicodedata.normalize('NFKD', text)
    
    return remove_quotes(text)


def clean_and_validate_text(
    text: str, 
    field_name: str = "text",
    min_length: int = 0
) -> str:
    """
    Clean and validate text data.
    
    Applies character normalization, removes excessive whitespace,
    and detects corrupted text patterns.
    
    Args:
        text: Input text to clean
        field_name: Name of field for logging purposes
        min_length: Minimum required length (returns "" if shorter)
    
    Returns:
        Cleaned text string, or "" if invalid
    """
    if not text or str(text) in ['nan', 'None', '']:
        return ""
    
    text = normalize_characters(str(text))
    
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Check for text corruption (excessive character repetition)
    if len(text) > 50:
        char_counts = Counter(text)
        most_common_char, most_common_count = char_counts.most_common(1)[0]
        # If any single character is more than 50% of the text, it's corrupted
        if most_common_count / len(text) > 0.5:
            return ""
    
    if len(text) < min_length:
        return ""
    
    return text


# Known corruption patterns in training data
CORRUPTION_PATTERNS = [
    "RE'RE'RE", "HeaderCode", "ฐาน", "'est'est'est", 
    "'es'es'es", "DHeaderCode"
]


def load_and_validate_data(
    training_targets_file: str,
    source_data_file: str,
    min_summary_length: int = 30,
    min_short_summary_length: int = 20,
    min_title_length: int = 5,
    min_abstracts_length: int = 50,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Load and validate training data from TSV files.
    
    Merges training targets with source data, validates all fields,
    and filters out corrupted samples.
    
    Args:
        training_targets_file: Path to TSV with generated summaries
        source_data_file: Path to TSV with source documents
        min_summary_length: Minimum length for abstract summaries
        min_short_summary_length: Minimum length for short summaries
        min_title_length: Minimum length for titles
        min_abstracts_length: Minimum length for source abstracts
        verbose: Whether to print progress information
    
    Returns:
        Validated DataFrame with cleaned data
    
    Raises:
        ValueError: If required columns are missing
    """
    if verbose:
        print(f"Loading training targets from: {training_targets_file}")
    
    training_df = pd.read_csv(training_targets_file, sep='\t')
    
    if verbose:
        print(f"✓ Loaded {len(training_df)} training samples")
        print(f"Loading source data from: {source_data_file}")
    
    source_df = pd.read_csv(source_data_file, sep='\t')
    
    if verbose:
        print(f"✓ Loaded {len(source_df)} source documents")
    
    # Merge on OriginalIndex -> Index
    merged_df = training_df.merge(
        source_df,
        left_on='OriginalIndex',
        right_on='Index',
        how='inner'
    )
    
    if verbose:
        print(f"✓ Successfully merged {len(merged_df)} samples")
    
    # Verify required columns
    required_cols = [
        'AbstractSummary', 'ShortSummary', 'Title', 
        'ConcatenatedAbstracts', 'TopKeywords'
    ]
    missing_cols = [col for col in required_cols if col not in merged_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Validate each sample
    valid_samples = []
    corrupted_count = 0
    
    iterator = merged_df.iterrows()
    if verbose:
        iterator = tqdm(iterator, total=len(merged_df), desc="Validating data")
    
    for idx, row in iterator:
        try:
            abstract_summary = clean_and_validate_text(
                row['AbstractSummary'], 'AbstractSummary'
            )
            short_summary = clean_and_validate_text(
                row['ShortSummary'], 'ShortSummary'
            )
            title = clean_and_validate_text(row['Title'], 'Title')
            concatenated_abstracts = clean_and_validate_text(
                row['ConcatenatedAbstracts'], 'ConcatenatedAbstracts'
            )
            keywords = clean_and_validate_text(row['TopKeywords'], 'TopKeywords')
            
            # Check for corruption patterns
            all_text = f"{abstract_summary} {short_summary} {title} {concatenated_abstracts}"
            is_corrupted = any(
                pattern in all_text for pattern in CORRUPTION_PATTERNS
            )
            
            if is_corrupted:
                corrupted_count += 1
                continue
            
            # Validate lengths and uniqueness
            if (len(abstract_summary) >= min_summary_length and
                len(short_summary) >= min_short_summary_length and 
                len(title) >= min_title_length and
                len(concatenated_abstracts) >= min_abstracts_length and
                abstract_summary != short_summary):  # Ensure distinct outputs
                
                valid_samples.append({
                    'AbstractSummary': abstract_summary,
                    'ShortSummary': short_summary,
                    'Title': title,
                    'ConcatenatedAbstracts': concatenated_abstracts,
                    'TopKeywords': keywords,
                    'OriginalIndex': row['OriginalIndex']
                })
        except Exception:
            continue
    
    validated_df = pd.DataFrame(valid_samples)
    
    if verbose:
        print(f"✓ Validation completed: {len(validated_df)}/{len(merged_df)} samples passed")
        print(f"⚠️  Corrupted samples removed: {corrupted_count}")
    
    return validated_df


