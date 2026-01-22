#!/usr/bin/env python3
"""
Quick debug script to check if English words exist for specific concepts in CogNet
"""

import csv
import sys

def check_concept(tsv_file, concept_id):
    """Check what languages and words exist for a specific concept."""
    
    print(f"\nSearching for concept: {concept_id}")
    print("="*70)
    
    found_entries = []
    
    with open(tsv_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t')
        header = next(reader)
        
        for row in reader:
            if len(row) < 5:
                continue
            
            if row[0] == concept_id:
                concept_id_col, lang1, word1, lang2, word2 = row[:5]
                found_entries.append({
                    'lang1': lang1,
                    'word1': word1,
                    'lang2': lang2,
                    'word2': word2
                })
    
    if not found_entries:
        print(f"❌ No entries found for concept {concept_id}")
        return
    
    print(f"✓ Found {len(found_entries)} entries for concept {concept_id}\n")
    
    # Group by language
    words_by_lang = {}
    for entry in found_entries:
        if entry['lang1'] not in words_by_lang:
            words_by_lang[entry['lang1']] = set()
        words_by_lang[entry['lang1']].add(entry['word1'])
        
        if entry['lang2'] not in words_by_lang:
            words_by_lang[entry['lang2']] = set()
        words_by_lang[entry['lang2']].add(entry['word2'])
    
    # Display results
    for lang in sorted(words_by_lang.keys()):
        words = ', '.join(sorted(words_by_lang[lang]))
        print(f"  {lang:4s}: {words}")
    
    # Check for English specifically
    if 'eng' in words_by_lang:
        print(f"\n✓ English words found: {', '.join(sorted(words_by_lang['eng']))}")
    else:
        print(f"\n❌ No English (eng) entries for this concept")


def sample_concepts_with_english(tsv_file, num_samples=10):
    """Find some example concepts that DO have English words."""
    
    print("\n" + "="*70)
    print(f"Finding {num_samples} sample concepts WITH English words")
    print("="*70)
    
    concepts_with_english = {}
    
    with open(tsv_file, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t')
        next(reader)  # Skip header
        
        for row in reader:
            if len(row) < 5:
                continue
            
            concept_id, lang1, word1, lang2, word2 = row[:5]
            
            if lang1 == 'eng' or lang2 == 'eng':
                if concept_id not in concepts_with_english:
                    concepts_with_english[concept_id] = set()
                
                if lang1 == 'eng':
                    concepts_with_english[concept_id].add(word1)
                if lang2 == 'eng':
                    concepts_with_english[concept_id].add(word2)
                
                if len(concepts_with_english) >= num_samples:
                    break
    
    print(f"\nFound {len(concepts_with_english)} concepts with English:\n")
    for concept_id, english_words in list(concepts_with_english.items())[:num_samples]:
        words = ', '.join(sorted(english_words))
        print(f"  {concept_id}: {words}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python debug_concept.py <cognet.tsv> [concept_id]")
        sys.exit(1)
    
    tsv_file = sys.argv[1]
    
    # If concept ID provided, check it
    if len(sys.argv) >= 3:
        concept_id = sys.argv[2]
        check_concept(tsv_file, concept_id)
    else:
        # Otherwise show samples with English
        sample_concepts_with_english(tsv_file, 20)
        
        print("\n" + "="*70)
        print("To check a specific concept, run:")
        print(f"  python debug_concept.py {tsv_file} <concept_id>")
        print("="*70)
