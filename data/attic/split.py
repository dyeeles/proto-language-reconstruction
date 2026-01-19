#!/usr/bin/env python3
"""
Split IPA strings into space-separated phonemes.

The phonemizer outputs IPA as continuous strings like "ˌaβundˈante".
The training script expects space-separated phonemes like "ˌa β u n d ˈa n t e".

This script converts the continuous IPA to space-separated format.
"""

import csv
import sys
import unicodedata

def split_ipa_to_phonemes(ipa_string):
    """
    Split IPA string into individual phonemes (characters).
    
    Treats each Unicode character as a separate phoneme, which works well for IPA
    since most IPA symbols are single Unicode characters (even with diacritics).
    """
    if not ipa_string.strip():
        return ''
    
    # Handle semicolon-separated multiple cognates
    if ';' in ipa_string:
        cognates = ipa_string.split(';')
        split_cognates = [split_ipa_to_phonemes(c.strip()) for c in cognates]
        return ';'.join(split_cognates)
    
    # Split into individual characters (phonemes)
    # Each character becomes a space-separated token
    phonemes = [char for char in ipa_string if char.strip()]
    return ' '.join(phonemes)


def process_csv(input_file, output_file):
    """Convert IPA CSV to space-separated phonemes."""
    
    print(f"Reading {input_file}...")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = list(reader.fieldnames)
    
    languages = [col for col in fieldnames if col != 'concept']
    
    print(f"Processing {len(rows)} rows...")
    print(f"Languages: {', '.join(languages)}")
    
    # Convert each language column
    for row in rows:
        for lang in languages:
            original = row[lang]
            row[lang] = split_ipa_to_phonemes(original)
    
    # Write output
    print(f"\nWriting {output_file}...")
    
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    
    print(f"\n✓ Done!")
    
    # Show example
    print(f"\nExample transformations:")
    for i in range(min(3, len(rows))):
        row = rows[i]
        print(f"\nRow {i+1} ({row['concept'][:30]}...):")
        for lang in languages[:3]:
            original_len = len(row[lang]) if row[lang] else 0
            phonemes = row[lang].split() if row[lang] else []
            print(f"  {lang:12s}: {len(phonemes):3d} phonemes")
            if phonemes:
                print(f"  {'':12s}  First 10: {' '.join(phonemes[:10])}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python split_ipa_phonemes.py <input.csv> <output.csv>")
        print("\nExample:")
        print("  python split_ipa_phonemes.py vocab-ipa-clean.csv vocab-ipa-split.csv")
        print("\nThis converts:")
        print("  'ˌaβundˈante'  →  'ˌ a β u n d ˈ a n t e'")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    process_csv(input_file, output_file)
