#!/usr/bin/env python3
"""
Remove outlier sequences from training data.

Removes rows where any sequence is suspiciously long (likely data artifacts).
"""

import csv
import sys

def filter_outliers(input_file, output_file, max_length=100):
    """Remove rows with sequences longer than max_length."""
    
    print(f"Reading {input_file}...")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = list(reader.fieldnames)
    
    languages = [col for col in fieldnames if col != 'concept']
    
    print(f"\nOriginal rows: {len(rows):,}")
    print(f"Max length threshold: {max_length}")
    
    # Filter rows
    clean_rows = []
    removed = []
    
    for row in rows:
        max_seq_len = 0
        problematic_lang = None
        
        for lang in languages:
            text = row[lang].strip()
            if text:
                phonemes = text.split()
                if len(phonemes) > max_seq_len:
                    max_seq_len = len(phonemes)
                    problematic_lang = lang
        
        if max_seq_len > max_length:
            removed.append((row['concept'], problematic_lang, max_seq_len))
        else:
            clean_rows.append(row)
    
    # Write cleaned data
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(clean_rows)
    
    print(f"\n{'='*70}")
    print("FILTERING RESULTS:")
    print(f"{'='*70}")
    print(f"Clean rows:  {len(clean_rows):,}")
    print(f"Removed:     {len(removed):,} ({len(removed)/len(rows)*100:.1f}%)")
    
    if removed:
        print(f"\nRemoved outliers (showing first 10):")
        for concept, lang, length in removed[:10]:
            print(f"  {concept[:40]:40s} {lang:10s} {length:5d} phonemes")
    
    print(f"\n✓ Cleaned data saved to: {output_file}")
    print(f"{'='*70}")
    
    return len(clean_rows), len(removed)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python filter_outliers.py <input.csv> <output.csv> [max_length]")
        print("\nExample:")
        print("  python filter_outliers.py vocab-ipa.csv vocab-ipa-filtered.csv 100")
        print("\nDefault max_length: 100 phonemes")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    max_length = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    
    filter_outliers(input_file, output_file, max_length)
