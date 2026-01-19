#!/usr/bin/env python3
"""
Diagnose vocabulary issues in IPA CSV data.
"""

import csv
import sys
from collections import Counter

def diagnose_vocab(csv_path):
    """Analyze the phoneme vocabulary in the CSV."""
    
    print(f"Analyzing {csv_path}...\n")
    
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    languages = [col for col in reader.fieldnames if col != 'concept']
    
    # Collect all phonemes
    all_phonemes = Counter()
    phoneme_examples = {}
    
    for lang in languages:
        print(f"\n{lang.upper()}:")
        lang_phonemes = []
        
        for row in rows:
            text = row[lang].strip()
            if text:
                # Split by spaces (as the training script does)
                phonemes = text.split()
                lang_phonemes.extend(phonemes)
        
        unique = set(lang_phonemes)
        print(f"  Total phonemes: {len(lang_phonemes):,}")
        print(f"  Unique phonemes: {len(unique):,}")
        
        # Show most common
        counter = Counter(lang_phonemes)
        print(f"  Most common (top 10):")
        for phoneme, count in counter.most_common(10):
            print(f"    '{phoneme}': {count}")
            if phoneme not in phoneme_examples:
                phoneme_examples[phoneme] = lang
        
        all_phonemes.update(lang_phonemes)
    
    print(f"\n{'='*70}")
    print("OVERALL VOCABULARY:")
    print(f"{'='*70}")
    print(f"Total phoneme tokens: {sum(all_phonemes.values()):,}")
    print(f"Unique phonemes: {len(all_phonemes):,}")
    
    # Check if phonemes are single characters (BAD) or IPA symbols (GOOD)
    single_char = sum(1 for p in all_phonemes if len(p) == 1)
    multi_char = len(all_phonemes) - single_char
    
    print(f"\nPhoneme length distribution:")
    print(f"  Single character: {single_char:,} ({single_char/len(all_phonemes)*100:.1f}%)")
    print(f"  Multi-character:  {multi_char:,} ({multi_char/len(all_phonemes)*100:.1f}%)")
    
    if single_char > multi_char:
        print("\n⚠️  WARNING: Most phonemes are single characters!")
        print("   This suggests the IPA conversion is treating each character as a phoneme")
        print("   instead of proper IPA symbols.")
    
    # Show examples
    print(f"\nExample phonemes:")
    for phoneme, lang in list(phoneme_examples.items())[:20]:
        print(f"  '{phoneme}' (len={len(phoneme)}) from {lang}")
    
    # Check a sample row
    print(f"\n{'='*70}")
    print("SAMPLE ROWS:")
    print(f"{'='*70}")
    for i in range(min(3, len(rows))):
        row = rows[i]
        print(f"\nRow {i+1}:")
        for lang in languages[:3]:  # Just show first 3 languages
            text = row[lang][:100]  # First 100 chars
            phonemes = text.split() if text else []
            print(f"  {lang:12s}: {text}")
            print(f"  {'':12s}  → {len(phonemes)} phonemes: {phonemes[:5]}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python diagnose_vocab.py <vocab-ipa.csv>")
        sys.exit(1)
    
    diagnose_vocab(sys.argv[1])
