#!/usr/bin/env python3
"""
Clean IPA CSV data for Latin reconstruction training.

Removes rows where:
- Latin (target) is empty
- ANY source language is empty (model can't handle missing data)

This ensures all training examples have complete data for all languages.
"""

import csv
import sys
import argparse

def clean_data(input_file, output_file, verbose=True):
    """Clean CSV data by removing rows with empty sequences."""
    
    if verbose:
        print(f"Reading {input_file}...")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = list(reader.fieldnames)
    
    # Get language columns (exclude 'concept')
    languages = [col for col in fieldnames if col != 'concept']
    
    if verbose:
        print(f"\nOriginal data:")
        print(f"  Rows: {len(rows)}")
        print(f"  Languages: {', '.join(languages)}")
    
    # Filter rows
    clean_rows = []
    removed_reasons = {
        'empty_latin': 0,
        'empty_source': 0,
    }
    
    for row in rows:
        # Check Latin (target)
        if not row['latin'].strip():
            removed_reasons['empty_latin'] += 1
            continue
        
        # Check source languages (all except latin)
        source_langs = [col for col in languages if col != 'latin']
        empty_sources = [lang for lang in source_langs if not row[lang].strip()]
        
        if empty_sources:
            removed_reasons['empty_source'] += 1
            if verbose and removed_reasons['empty_source'] <= 3:
                print(f"  Example: Concept {row['concept'][:20]}... missing: {', '.join(empty_sources[:3])}")
            continue
        
        # Row is complete
        clean_rows.append(row)
    
    # Write cleaned data
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(clean_rows)
    
    if verbose:
        print(f"\n{'='*70}")
        print("CLEANING RESULTS:")
        print(f"{'='*70}")
        print(f"Original rows:     {len(rows):5,}")
        print(f"Clean rows:        {len(clean_rows):5,}")
        print(f"Removed:           {len(rows) - len(clean_rows):5,}")
        print(f"\nRemoval reasons:")
        print(f"  Empty Latin:     {removed_reasons['empty_latin']:5,}")
        print(f"  Empty source(s): {removed_reasons['empty_source']:5,}")
        print(f"\n✓ Cleaned data saved to: {output_file}")
        print(f"{'='*70}")
    
    return len(clean_rows), len(rows)


def analyze_only(input_file):
    """Analyze data without cleaning."""
    
    print(f"Analyzing {input_file}...")
    
    with open(input_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = list(reader.fieldnames)
    
    languages = [col for col in fieldnames if col != 'concept']
    source_langs = [col for col in languages if col != 'latin']
    
    print(f"\nTotal rows: {len(rows)}")
    print(f"Languages: {', '.join(languages)}")
    
    # Count empty cells per language
    empty_counts = {lang: 0 for lang in languages}
    for row in rows:
        for lang in languages:
            if not row[lang].strip():
                empty_counts[lang] += 1
    
    print(f"\n{'='*70}")
    print("EMPTY CELLS PER LANGUAGE:")
    print(f"{'='*70}")
    for lang in languages:
        count = empty_counts[lang]
        pct = (count / len(rows)) * 100
        print(f"  {lang:12s}: {count:5,} ({pct:5.1f}%)")
    
    # Count rows with any empty cell
    rows_with_empty = sum(1 for row in rows if any(not row[lang].strip() for lang in languages))
    rows_complete = len(rows) - rows_with_empty
    
    print(f"\n{'='*70}")
    print("ROW COMPLETENESS:")
    print(f"{'='*70}")
    print(f"  Complete rows:   {rows_complete:5,} ({(rows_complete/len(rows))*100:5.1f}%)")
    print(f"  Incomplete rows: {rows_with_empty:5,} ({(rows_with_empty/len(rows))*100:5.1f}%)")
    print(f"{'='*70}")
    
    # Show examples of incomplete rows
    print(f"\nExample incomplete rows:")
    incomplete_count = 0
    for row in rows:
        empty_langs = [lang for lang in languages if not row[lang].strip()]
        if empty_langs and incomplete_count < 5:
            concept = row['concept'][:30] + '...' if len(row['concept']) > 30 else row['concept']
            print(f"  {concept:35s} missing: {', '.join(empty_langs)}")
            incomplete_count += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Clean IPA CSV data for training',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('input', help='Input CSV file')
    parser.add_argument('output', nargs='?', help='Output cleaned CSV file')
    parser.add_argument('--analyze', action='store_true', 
                       help='Only analyze, do not clean')
    parser.add_argument('--quiet', action='store_true',
                       help='Minimal output')
    
    args = parser.parse_args()
    
    if args.analyze:
        analyze_only(args.input)
    else:
        if not args.output:
            print("Error: Output file required for cleaning")
            print("Usage: python clean_ipa_data.py input.csv output.csv")
            print("   Or: python clean_ipa_data.py input.csv --analyze")
            sys.exit(1)
        
        clean_data(args.input, args.output, verbose=not args.quiet)
