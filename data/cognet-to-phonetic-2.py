#!/usr/bin/env python3
"""
Complete CogNet to Training Pipeline with PanPhon Phonetic Features
Modified to extract English glosses directly from CogNet data

Usage:
    python cognet_pipeline.py <cognet.tsv> <output.csv> [--skip-steps STEPS]
    
Example:
    python cognet_pipeline.py CogNet-v2.0.tsv training_data.csv
    python cognet_pipeline.py CogNet-v2.0.tsv training_data.csv --skip-steps extract --big-five

Requirements:
    pip install phonemizer panphon tqdm
"""

import csv
import sys
import argparse
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from phonemizer import phonemize
import time
import json
import panphon

# Increase CSV field size limit for large fields in CogNet
csv.field_size_limit(sys.maxsize)

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


# ============================================================================
# Configuration
# ============================================================================

# ISO 639-3 language codes
LATIN_CODE = 'lat'
ENGLISH_CODE = 'eng'  # NEW: for extracting English glosses
ROMANCE_CODES = {
    'spa': 'Spanish',
    'por': 'Portuguese', 
    'fra': 'French',
    'ita': 'Italian',
    'ron': 'Romanian',
    'cat': 'Catalan',
}

# espeak-ng language codes (only languages with support)
ESPEAK_CODES = {
    'latin': 'la',
    'spanish': 'es',
    'portuguese': 'pt',
    'french': 'fr-fr',
    'catalan': 'ca',
    'italian': 'it',
    'romanian': 'ro',
}

# Default: all languages
LANGUAGES = ['latin', 'spanish', 'portuguese', 'french', 'catalan', 'italian', 'romanian']

# Big five Romance languages (excludes Catalan)
BIG_FIVE_LANGUAGES = ['latin', 'spanish', 'portuguese', 'french', 'italian', 'romanian']
BIG_FIVE_CODES = ['spa', 'por', 'fra', 'ita', 'ron']


# ============================================================================
# PanPhon Setup
# ============================================================================

# Initialize PanPhon feature table (done once globally)
FEATURE_TABLE = panphon.FeatureTable()

# Get feature names for reference
FEATURE_NAMES = FEATURE_TABLE.names

print(f"Loaded PanPhon with {len(FEATURE_NAMES)} features: {', '.join(FEATURE_NAMES[:10])}...")


# ============================================================================
# Phonetic Feature Conversion using PanPhon
# ============================================================================

def ipa_string_to_feature_vectors(ipa_string):
    """
    Convert IPA string to sequence of PanPhon feature vectors.
    
    Args:
        ipa_string: IPA phonetic transcription
        
    Returns:
        List of feature vectors (each is a list of feature values)
    """
    if not ipa_string or not ipa_string.strip():
        return []
    
    # If there are multiple semicolon-separated cognates, take only the first one
    if ';' in ipa_string:
        ipa_string = ipa_string.split(';')[0].strip()
    
    try:
        # PanPhon converts IPA string to list of feature vectors
        # With numeric=True, it returns lists directly (not dictionaries)
        feature_vectors = FEATURE_TABLE.word_to_vector_list(ipa_string, numeric=True)
        
        return feature_vectors
        
    except Exception as e:
        print(f"\n  Warning: Could not convert '{ipa_string}': {e}", file=sys.stderr)
        return []


def features_to_json_string(feature_vectors):
    """Convert feature vector sequence to compact JSON string."""
    return json.dumps(feature_vectors, separators=(',', ':'))


def json_string_to_features(json_string):
    """Convert JSON string back to feature vectors."""
    if not json_string or not json_string.strip():
        return []
    return json.loads(json_string)


# ============================================================================
# Step 1: Extract from CogNet
# ============================================================================

def extract_cognet(input_tsv, temp_file, lang_codes=None):
    """Extract Latin → Romance cognates from CogNet with English glosses."""
    
    if lang_codes is None:
        lang_codes = ['spa', 'por', 'fra', 'cat', 'ita', 'ron']
    
    print("\n" + "="*70)
    print("STEP 1: EXTRACTING FROM COGNET")
    print("="*70)
    print(f"Input: {input_tsv}")
    print(f"Languages: {', '.join([ROMANCE_CODES[c] for c in lang_codes if c in ROMANCE_CODES])}")
    
    # Dictionary: concept_id -> {language -> set of words, 'english' -> set of English glosses}
    cognates_by_concept = defaultdict(lambda: defaultdict(set))
    
    with open(input_tsv, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t')
        next(reader)  # Skip header
        
        line_count = 0
        relevant_pairs = 0
        english_glosses_found = 0
        
        for row in reader:
            line_count += 1
            
            if line_count % 100000 == 0:
                print(f"  Processed {line_count:,} lines, found {relevant_pairs:,} relevant pairs, {english_glosses_found:,} English glosses...")
            
            if len(row) < 5:
                continue
            
            concept_id, lang1, word1, lang2, word2 = row[:5]
            
            # NEW: Extract English glosses when we see 'eng' as a language
            if lang1 == ENGLISH_CODE:
                cognates_by_concept[concept_id]['english'].add(word1.lower())
                english_glosses_found += 1
            if lang2 == ENGLISH_CODE:
                cognates_by_concept[concept_id]['english'].add(word2.lower())
                english_glosses_found += 1
            
            # Check if either language is Latin or a Romance language
            languages_of_interest = {LATIN_CODE} | set(lang_codes)
            
            if lang1 in languages_of_interest or lang2 in languages_of_interest:
                cognates_by_concept[concept_id][lang1].add(word1.lower())
                cognates_by_concept[concept_id][lang2].add(word2.lower())
                relevant_pairs += 1
    
    print(f"\n  Total lines: {line_count:,}")
    print(f"  Relevant pairs: {relevant_pairs:,}")
    print(f"  English glosses found: {english_glosses_found:,}")
    print(f"  Concepts with Latin/Romance: {len(cognates_by_concept):,}")
    
    # Filter to concepts with Latin AND at least one Romance language
    latin_romance_concepts = {}
    
    for concept_id, lang_words in cognates_by_concept.items():
        if LATIN_CODE in lang_words:
            has_romance = any(lang in lang_codes for lang in lang_words.keys())
            if has_romance:
                latin_romance_concepts[concept_id] = lang_words
    
    print(f"  Concepts with Latin + Romance: {len(latin_romance_concepts):,}")
    
    # Map language codes to column names
    lang_code_to_name = {
        'spa': 'spanish',
        'por': 'portuguese',
        'fra': 'french',
        'cat': 'catalan',
        'ita': 'italian',
        'ron': 'romanian'
    }
    
    # Write to CSV with English column
    print(f"\n  Writing to {temp_file}...")
    
    header = ['concept', 'english', 'latin'] + [lang_code_to_name[c] for c in lang_codes]
    
    with open(temp_file, 'w', encoding='utf-8', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(header)
        
        rows_written = 0
        concepts_with_english = 0
        
        for concept_id, lang_words in sorted(latin_romance_concepts.items()):
            latin_words = lang_words.get(LATIN_CODE, set())
            english_words = lang_words.get('english', set())
            
            # Use English gloss if available, otherwise use concept_id
            english_gloss = ';'.join(sorted(english_words)) if english_words else concept_id
            if english_words:
                concepts_with_english += 1
            
            for latin_word in sorted(latin_words):
                row = [concept_id, english_gloss, latin_word]
                
                for lang_code in lang_codes:
                    words = lang_words.get(lang_code, set())
                    row.append(';'.join(sorted(words)) if words else '')
                
                writer.writerow(row)
                rows_written += 1
    
    print(f"  ✓ Extracted {rows_written:,} rows")
    print(f"  ✓ {concepts_with_english:,} concepts have English glosses ({concepts_with_english/len(latin_romance_concepts)*100:.1f}%)")
    return rows_written


# ============================================================================
# Step 2: Convert to IPA
# ============================================================================

def convert_language_batch(words, language):
    """Convert batch of words to IPA, handling semicolon-separated cognates."""
    
    if not words:
        return []
    
    # Split semicolon-separated cognates and track positions
    all_individual_words = []
    word_mappings = []
    
    for i, word_entry in enumerate(words):
        if not word_entry or not word_entry.strip():
            word_mappings.append((i, []))
            continue
        
        individual_words = [w.strip() for w in word_entry.split(';') if w.strip()]
        
        start_pos = len(all_individual_words)
        all_individual_words.extend(individual_words)
        end_pos = len(all_individual_words)
        
        word_mappings.append((i, list(range(start_pos, end_pos))))
    
    if not all_individual_words:
        return [''] * len(words)
    
    try:
        lang_code = ESPEAK_CODES[language]
        
        ipa_results = phonemize(
            all_individual_words,
            language=lang_code,
            backend='espeak',
            strip=True,
            preserve_punctuation=False,
            with_stress=True,
            njobs=1
        )
        
        # Reconstruct with semicolons
        results = []
        for row_idx, positions in word_mappings:
            if not positions:
                results.append('')
            else:
                row_ipas = [ipa_results[pos].strip() if ipa_results[pos] else '' for pos in positions]
                results.append(';'.join(row_ipas))
        
        return results
        
    except Exception as e:
        print(f"\n  Warning: Batch conversion failed for {language}: {e}", file=sys.stderr)
        return words


def convert_to_ipa(input_file, temp_file, languages, max_workers=5):
    """Convert all words to IPA."""
    
    print("\n" + "="*70)
    print("STEP 2: CONVERTING TO IPA")
    print("="*70)
    
    start_time = time.time()
    
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    num_rows = len(rows)
    print(f"  Processing {num_rows:,} rows across {len(languages)} languages...")
    
    # Extract words per language
    language_words = {}
    concepts = [row['concept'] for row in rows]
    english_glosses = [row['english'] for row in rows]  # NEW: preserve English
    
    for language in languages:
        language_words[language] = [row[language] for row in rows]
    
    # Convert in parallel
    print(f"  Converting with {max_workers} parallel workers...")
    
    converted_data = {'concept': concepts, 'english': english_glosses}  # NEW: include English
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_language = {
            executor.submit(convert_language_batch, language_words[lang], lang): lang
            for lang in languages
        }
        
        if HAS_TQDM:
            pbar = tqdm(total=len(languages), desc="  Languages", unit="lang")
        
        for future in as_completed(future_to_language):
            language = future_to_language[future]
            converted_data[language] = future.result()
            
            if HAS_TQDM:
                pbar.update(1)
            else:
                print(f"    ✓ {language}")
        
        if HAS_TQDM:
            pbar.close()
    
    # Write output
    with open(temp_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['concept', 'english'] + languages)  # NEW: include English
        writer.writeheader()
        
        for i in range(num_rows):
            row = {lang: converted_data[lang][i] for lang in ['concept', 'english'] + languages}
            writer.writerow(row)
    
    elapsed = time.time() - start_time
    print(f"  ✓ Converted in {elapsed:.1f} seconds")


# ============================================================================
# Step 3: Clean data
# ============================================================================

def clean_data(input_file, temp_file, languages):
    """Remove rows with empty sequences."""
    
    print("\n" + "="*70)
    print("STEP 3: CLEANING DATA")
    print("="*70)
    
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    print(f"  Original rows: {len(rows):,}")
    
    # Remove rows with any empty field (except English which is just metadata)
    clean_rows = []
    for row in rows:
        if row['latin'].strip() and all(row[lang].strip() for lang in languages if lang != 'latin'):
            clean_rows.append(row)
    
    with open(temp_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['concept', 'english'] + languages)  # NEW: include English
        writer.writeheader()
        writer.writerows(clean_rows)
    
    removed = len(rows) - len(clean_rows)
    print(f"  Clean rows: {len(clean_rows):,}")
    print(f"  Removed: {removed:,} ({removed/len(rows)*100:.1f}%)")
    print(f"  ✓ Data cleaned")


# ============================================================================
# Step 4: Convert to PanPhon Phonetic Features
# ============================================================================

def convert_to_features(input_file, output_file, languages):
    """Convert IPA strings to PanPhon phonetic feature vectors."""
    
    print("\n" + "="*70)
    print("STEP 4: CONVERTING TO PANPHON PHONETIC FEATURES")
    print("="*70)
    
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    print(f"  Processing {len(rows):,} rows...")
    print(f"  Feature system: PanPhon (Mortensen et al. 2016)")
    print(f"  Feature dimensions: {len(FEATURE_NAMES)}")
    print(f"  Features: {', '.join(FEATURE_NAMES)}")
    
    # Statistics
    total_conversions = 0
    failed_conversions = 0
    
    # Convert each cell to feature vectors (skip 'english' column - keep as text)
    if HAS_TQDM:
        pbar = tqdm(total=len(rows) * len(languages), desc="  Converting", unit="cell")
    
    for row in rows:
        for lang in languages:
            ipa_string = row[lang]
            
            if ipa_string and ipa_string.strip():
                feature_vectors = ipa_string_to_feature_vectors(ipa_string)
                
                if feature_vectors:
                    total_conversions += 1
                    row[lang] = features_to_json_string(feature_vectors)
                else:
                    failed_conversions += 1
                    row[lang] = json.dumps([])
            else:
                row[lang] = json.dumps([])
            
            if HAS_TQDM:
                pbar.update(1)
    
    if HAS_TQDM:
        pbar.close()
    
    # Write final output
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['concept', 'english'] + languages)  # NEW: include English
        writer.writeheader()
        writer.writerows(rows)
    
    print(f"  ✓ Features saved to {output_file}")
    print(f"\n  Conversion statistics:")
    print(f"    Successful: {total_conversions:,}")
    print(f"    Failed: {failed_conversions:,}")
    if total_conversions + failed_conversions > 0:
        success_rate = total_conversions / (total_conversions + failed_conversions) * 100
        print(f"    Success rate: {success_rate:.1f}%")
    
    # Show sample
    print(f"\n  Sample row:")
    sample = rows[0]
    print(f"    Concept: {sample['concept']}")
    print(f"    English: {sample['english']}")
    for lang in languages[:3]:
        features = json_string_to_features(sample[lang])
        print(f"    {lang:12s}: {len(features):3d} phonemes")
        if features:
            print(f"                  First phoneme: {features[0]}")


# ============================================================================
# Main Pipeline
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Complete CogNet to training data pipeline with PanPhon phonetic features',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="""
Reference:
  Mortensen, D. R., Littell, P., Bharadwaj, A., Goyal, K., Dyer, C., & Levin, L. (2016).
  PanPhon: A Resource for Mapping IPA Segments to Articulatory Feature Vectors.
  COLING 2016.
        """
    )
    parser.add_argument('input', help='Input CogNet TSV file')
    parser.add_argument('output', help='Output training CSV file')
    parser.add_argument('--skip-steps', nargs='+', 
                       choices=['extract', 'ipa', 'clean', 'features'],
                       help='Skip specific pipeline steps (for debugging)')
    parser.add_argument('--workers', type=int, default=5,
                       help='Number of parallel workers for IPA conversion')
    parser.add_argument('--keep-temp', action='store_true',
                       help='Keep temporary files')
    parser.add_argument('--big-five', action='store_true',
                       help='Use only the big five Romance languages (Spanish, Portuguese, French, Italian, Romanian) - excludes Catalan')
    
    args = parser.parse_args()
    
    # Determine which languages to use
    if args.big_five:
        languages = BIG_FIVE_LANGUAGES
        lang_codes = BIG_FIVE_CODES
    else:
        languages = LANGUAGES
        lang_codes = ['spa', 'por', 'fra', 'cat', 'ita', 'ron']
    
    print("\n" + "="*70)
    print("COGNET TO TRAINING DATA PIPELINE (PANPHON FEATURES)")
    print("="*70)
    print(f"Input:  {args.input}")
    print(f"Output: {args.output}")
    print(f"Mode:   {'Big Five' if args.big_five else 'All Romance languages'}")
    
    skip_steps = set(args.skip_steps or [])
    
    # Temporary files
    temp_dir = Path('temp_pipeline')
    temp_dir.mkdir(exist_ok=True)
    
    temp1 = temp_dir / '1_extracted.csv'
    temp2 = temp_dir / '2_ipa.csv'
    temp3 = temp_dir / '3_clean.csv'
    
    try:
        # Step 1: Extract
        if 'extract' not in skip_steps:
            extract_cognet(args.input, temp1, lang_codes)
        else:
            print("\n  Skipping extraction step")
        
        # Step 2: IPA
        if 'ipa' not in skip_steps:
            convert_to_ipa(temp1, temp2, languages, args.workers)
        else:
            print("\n  Skipping IPA conversion step")
        
        # Step 3: Clean
        if 'clean' not in skip_steps:
            clean_data(temp2, temp3, languages)
        else:
            print("\n  Skipping cleaning step")
        
        # Step 4: Features
        if 'features' not in skip_steps:
            convert_to_features(temp3, args.output, languages)
        else:
            print("\n  Skipping feature conversion step")
        
        print("\n" + "="*70)
        print("✓ PIPELINE COMPLETE")
        print("="*70)
        print(f"Training data ready: {args.output}")
        print(f"\nData format:")
        print(f"  - 'concept': WordNet synset ID")
        print(f"  - 'english': English gloss/word for the concept")
        print(f"  - Language columns contain JSON arrays of phonetic feature vectors")
        print(f"  - Each feature vector has {len(FEATURE_NAMES)} dimensions (PanPhon standard)")
        print(f"  - Features: {', '.join(FEATURE_NAMES)}")
        print(f"\nNext step:")
        print(f"  Implement GNN training script to process these feature vectors")
        print(f"\nCitation:")
        print(f"  Mortensen et al. (2016) 'PanPhon: A Resource for Mapping IPA")
        print(f"  Segments to Articulatory Feature Vectors' COLING 2016")
        print("="*70)
        
    finally:
        # Cleanup
        if not args.keep_temp:
            import shutil
            if temp_dir.exists():
                shutil.rmtree(temp_dir)
                print(f"\n  Cleaned up temporary files")
        else:
            print(f"\n  Temporary files kept in: {temp_dir}")


if __name__ == "__main__":
    main()
