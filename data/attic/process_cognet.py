#!/usr/bin/env python3
"""
Process CogNet database to extract Latin → Romance language cognates.
"""

import csv
from collections import defaultdict
import sys

# Increase CSV field size limit for large fields
csv.field_size_limit(sys.maxsize)

# ISO 639-3 language codes
LATIN_CODE = 'lat'
ROMANCE_CODES = {
    'spa': 'Spanish',
    'por': 'Portuguese', 
    'fra': 'French',
    'ita': 'Italian',
    'ron': 'Romanian',
    'cat': 'Catalan',
    # Removed: Galician, Corsican, Occitan, Sardinian (not supported by espeak)
}

def process_cognet(input_file, output_csv='latin_romance_cognates.csv'):
    """Extract cognates involving Latin and Romance languages."""
    print(f"Processing {input_file}...")
    
    # Dictionary: concept_id -> {language -> set of words}
    cognates_by_concept = defaultdict(lambda: defaultdict(set))
    
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t')
        next(reader)  # Skip header
        
        line_count = 0
        relevant_pairs = 0
        
        for row in reader:
            line_count += 1
            
            if line_count % 100000 == 0:
                print(f"Processed {line_count:,} lines, found {relevant_pairs:,} relevant pairs...")
            
            if len(row) < 5:
                continue
            
            concept_id, lang1, word1, lang2, word2 = row[:5]
            
            # Check if either language is Latin or a Romance language
            languages_of_interest = {LATIN_CODE} | set(ROMANCE_CODES.keys())
            
            if lang1 in languages_of_interest or lang2 in languages_of_interest:
                cognates_by_concept[concept_id][lang1].add(word1.lower())
                cognates_by_concept[concept_id][lang2].add(word2.lower())
                relevant_pairs += 1
    
    print(f"\nTotal lines: {line_count:,}")
    print(f"Relevant pairs: {relevant_pairs:,}")
    print(f"Concepts with Latin/Romance: {len(cognates_by_concept):,}")
    
    # Filter to concepts with Latin AND at least one Romance language
    latin_romance_concepts = {}
    
    for concept_id, lang_words in cognates_by_concept.items():
        if LATIN_CODE in lang_words:
            has_romance = any(lang in ROMANCE_CODES for lang in lang_words.keys())
            if has_romance:
                latin_romance_concepts[concept_id] = lang_words
    
    print(f"Concepts with Latin + Romance: {len(latin_romance_concepts):,}")
    
    # Write to CSV
    print(f"\nWriting to {output_csv}...")
    
    with open(output_csv, 'w', encoding='utf-8', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['concept', 'latin', 'spanish', 'portuguese', 
                        'french', 'catalan', 'italian', 'romanian'])
        
        rows_written = 0
        for concept_id, lang_words in sorted(latin_romance_concepts.items()):
            latin_words = lang_words.get(LATIN_CODE, set())
            
            for latin_word in sorted(latin_words):
                row = [concept_id, latin_word]
                
                for lang_code in ['spa', 'por', 'fra', 'cat', 'ita', 'ron']:
                    words = lang_words.get(lang_code, set())
                    row.append(';'.join(sorted(words)) if words else '')
                
                writer.writerow(row)
                rows_written += 1
    
    print(f"✓ Done! {rows_written:,} rows written to {output_csv}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python process_cognet.py <cognet_file.tsv>")
        print("Example: python process_cognet.py CogNet-v2.0.tsv")
        sys.exit(1)
    
    input_file = sys.argv[1]
    process_cognet(input_file)
