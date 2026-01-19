#!/usr/bin/env python3
"""Check sequence lengths in training data."""

import csv
import sys

def check_lengths(csv_path):
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    languages = [col for col in reader.fieldnames if col != 'concept']
    
    print(f"Analyzing {csv_path}...\n")
    print(f"Total rows: {len(rows)}")
    print(f"\nSequence length statistics:\n")
    
    for lang in languages:
        lengths = []
        for row in rows:
            text = row[lang].strip()
            if text:
                # Count space-separated phonemes
                phonemes = text.split()
                lengths.append(len(phonemes))
        
        if lengths:
            print(f"{lang:12s}: min={min(lengths):3d}, max={max(lengths):3d}, avg={sum(lengths)/len(lengths):6.1f}")
            
            # Show distribution
            over_30 = sum(1 for l in lengths if l > 30)
            over_50 = sum(1 for l in lengths if l > 50)
            over_100 = sum(1 for l in lengths if l > 100)
            
            if over_30 > 0:
                print(f"{'':12s}  Sequences > 30: {over_30} ({over_30/len(lengths)*100:.1f}%)")
            if over_50 > 0:
                print(f"{'':12s}  Sequences > 50: {over_50} ({over_50/len(lengths)*100:.1f}%)")
            if over_100 > 0:
                print(f"{'':12s}  Sequences > 100: {over_100} ({over_100/len(lengths)*100:.1f}%)")
    
    # Find longest sequences
    print(f"\nLongest sequences:")
    all_lengths = []
    for row in rows:
        for lang in languages:
            text = row[lang].strip()
            if text:
                phonemes = text.split()
                all_lengths.append((len(phonemes), lang, text[:80] + '...' if len(text) > 80 else text))
    
    all_lengths.sort(reverse=True)
    for length, lang, text in all_lengths[:5]:
        print(f"  {length:3d} phonemes ({lang:10s}): {text}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python check_lengths.py <vocab.csv>")
        sys.exit(1)
    
    check_lengths(sys.argv[1])
