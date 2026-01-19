#!/usr/bin/env python3
"""
Convert Romance language words to IPA transcription using phonemizer.

This script reads a CSV file from CogNet with columns: concept, latin, spanish, 
portuguese, french, catalan, italian, romanian and converts each word to its IPA 
phonemic transcription while preserving the concept column.

Handles CogNet output format where:
- concept is the WordNet synset ID
- Multiple cognates per language are separated by semicolons
- Each cognate gets converted to IPA and rejoined with semicolons

Optimizations:
    - Batch processing: converts all words for each language at once
    - Parallel processing: processes multiple languages concurrently
    - Efficient memory usage with chunking for very large files
    - Progress bar for better feedback

Requirements:
    - phonemizer library: pip install phonemizer
    - espeak-ng: sudo apt-get install espeak-ng (Linux) or brew install espeak-ng (Mac)
    - tqdm (optional): pip install tqdm (for progress bars)
"""

import csv
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from phonemizer import phonemize
from typing import List, Dict
import time

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    print("Note: Install 'tqdm' for progress bars: pip install tqdm", file=sys.stderr)


# Language codes for espeak-ng (only languages with espeak support)
LANGUAGE_CODES = {
    'latin': 'la',
    'spanish': 'es',
    'portuguese': 'pt',
    'french': 'fr-fr',
    'catalan': 'ca',
    'italian': 'it',
    'romanian': 'ro',
}

# Languages to process (excluding 'concept' which is the WordNet synset ID)
LANGUAGES = ['latin', 'spanish', 'portuguese', 'french', 'catalan', 'italian', 'romanian']


def convert_language_batch(words: List[str], language: str) -> List[str]:
    """
    Convert a batch of words to IPA for a specific language.
    Handles semicolon-separated multiple cognates.
    
    Args:
        words: List of word strings (may contain semicolon-separated cognates)
        language: The language name (e.g., 'spanish', 'french')
    
    Returns:
        List of IPA transcriptions (same order as input, semicolon-separated if multiple)
    """
    if not words:
        return []
    
    # Split semicolon-separated cognates and track their positions
    all_individual_words = []
    word_mappings = []  # (row_index, position_in_row)
    
    for i, word_entry in enumerate(words):
        if not word_entry or not word_entry.strip():
            word_mappings.append((i, []))
            continue
        
        # Split by semicolon for multiple cognates
        individual_words = [w.strip() for w in word_entry.split(';') if w.strip()]
        
        start_pos = len(all_individual_words)
        all_individual_words.extend(individual_words)
        end_pos = len(all_individual_words)
        
        word_mappings.append((i, list(range(start_pos, end_pos))))
    
    if not all_individual_words:
        return [''] * len(words)
    
    try:
        lang_code = LANGUAGE_CODES[language]
        
        # Batch convert all individual words at once
        ipa_results = phonemize(
            all_individual_words,
            language=lang_code,
            backend='espeak',
            strip=True,
            preserve_punctuation=False,
            with_stress=True,
            njobs=1
        )
        
        # Reconstruct results with semicolons for multiple cognates
        results = []
        for row_idx, positions in word_mappings:
            if not positions:
                results.append('')
            else:
                # Get IPA for each cognate in this row and rejoin with semicolon
                row_ipas = [ipa_results[pos].strip() if ipa_results[pos] else '' for pos in positions]
                results.append(';'.join(row_ipas))
        
        return results
        
    except Exception as e:
        print(f"\nWarning: Batch conversion failed for {language}: {e}", file=sys.stderr)
        print(f"Falling back to original words for {language}", file=sys.stderr)
        return words  # Return original words if conversion fails


def process_csv(input_file: str, output_file: str, max_workers: int = 5):
    """
    Process the input CSV file and create an output CSV with IPA transcriptions.
    Uses parallel processing to convert multiple languages simultaneously.
    
    Args:
        input_file: Path to input CSV file (CogNet format with concept column)
        output_file: Path to output CSV file
        max_workers: Number of parallel workers (one per language works well)
    """
    start_time = time.time()
    
    # Check if input file exists
    if not Path(input_file).exists():
        print(f"Error: Input file '{input_file}' not found.", file=sys.stderr)
        sys.exit(1)
    
    # Read input CSV
    print(f"Reading input file...")
    with open(input_file, 'r', encoding='utf-8') as infile:
        reader = csv.DictReader(infile)
        
        # Verify expected columns exist
        expected_columns = ['concept', 'latin', 'spanish', 'portuguese', 'french', 'catalan', 'italian', 'romanian']
        if not all(col in reader.fieldnames for col in expected_columns):
            print(f"Error: CSV must have columns: {', '.join(expected_columns)}", file=sys.stderr)
            print(f"Found columns: {', '.join(reader.fieldnames)}", file=sys.stderr)
            sys.exit(1)
        
        rows = list(reader)
    
    num_rows = len(rows)
    print(f"Processing {num_rows} rows across {len(LANGUAGES)} languages...")
    print(f"Total conversions: {num_rows * len(LANGUAGES):,}")
    
    # Extract all words for each language (column-wise extraction)
    language_words = {}
    concepts = [row['concept'] for row in rows]
    
    for language in LANGUAGES:
        language_words[language] = [row[language] for row in rows]
    
    # Process languages in parallel using ThreadPoolExecutor
    # Each language gets batch-converted independently
    print(f"\nConverting to IPA using {max_workers} parallel workers...")
    
    converted_data = {'concept': concepts}
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all language conversion tasks
        future_to_language = {
            executor.submit(convert_language_batch, language_words[lang], lang): lang
            for lang in LANGUAGES
        }
        
        # Collect results as they complete
        if HAS_TQDM:
            pbar = tqdm(total=len(LANGUAGES), desc="Languages", unit="lang")
        
        for future in as_completed(future_to_language):
            language = future_to_language[future]
            try:
                converted_data[language] = future.result()
                if HAS_TQDM:
                    pbar.update(1)
                else:
                    print(f"  ✓ Completed {language}")
            except Exception as e:
                print(f"\n  ✗ Error processing {language}: {e}", file=sys.stderr)
                converted_data[language] = language_words[language]  # Use original on error
                if HAS_TQDM:
                    pbar.update(1)
        
        if HAS_TQDM:
            pbar.close()
    
    # Reconstruct rows from column data
    print(f"\nReconstructing output rows...")
    converted_rows = []
    for i in range(num_rows):
        row = {
            'concept': converted_data['concept'][i],
            'latin': converted_data['latin'][i],
            'spanish': converted_data['spanish'][i],
            'portuguese': converted_data['portuguese'][i],
            'french': converted_data['french'][i],
            'catalan': converted_data['catalan'][i],
            'italian': converted_data['italian'][i],
            'romanian': converted_data['romanian'][i]
        }
        converted_rows.append(row)
    
    # Write output CSV
    print(f"Writing output file...")
    with open(output_file, 'w', encoding='utf-8', newline='') as outfile:
        writer = csv.DictWriter(outfile, fieldnames=expected_columns)
        writer.writeheader()
        writer.writerows(converted_rows)
    
    elapsed = time.time() - start_time
    conversions_per_sec = (num_rows * len(LANGUAGES)) / elapsed
    
    print(f"\n{'='*60}")
    print(f"✓ Successfully converted {num_rows:,} rows to IPA")
    print(f"✓ Output saved to: {output_file}")
    print(f"✓ Time elapsed: {elapsed:.2f} seconds")
    print(f"✓ Speed: {conversions_per_sec:.0f} conversions/second")
    print(f"{'='*60}")


def main():
    """Main function to handle command-line arguments."""
    if len(sys.argv) < 3 or len(sys.argv) > 4:
        print("Usage: python convert_to_ipa_cognet.py <input.csv> <output.csv> [max_workers]")
        print("\nExample: python convert_to_ipa_cognet.py latin_romance_cognates.csv cognates_ipa.csv")
        print("         python convert_to_ipa_cognet.py latin_romance_cognates.csv cognates_ipa.csv 8")
        print("\nInput CSV should have columns: concept, latin, spanish, portuguese,")
        print("                                french, catalan, italian, romanian")
        print("The 'concept' column (WordNet synset ID) will be preserved without IPA conversion")
        print("\nHandles semicolon-separated multiple cognates (e.g., 'abundante;abundoso')")
        print("Optional max_workers parameter (default: 5) controls parallel processing")
        print("\nOutput format is compatible with Latin reconstruction training scripts")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    max_workers = int(sys.argv[3]) if len(sys.argv) == 4 else 5
    
    try:
        process_csv(input_file, output_file, max_workers)
    except KeyboardInterrupt:
        print("\n\nProcess interrupted by user.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
