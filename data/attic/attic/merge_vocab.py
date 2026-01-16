#!/usr/bin/env python3
"""
Merge multiple CSV files based on matching values in their second (Latin) columns.
Output contains entries where the Latin word appears in ALL input files.
"""

import csv
import sys
from collections import defaultdict
from itertools import product


def merge_csv_files(input_files, output_path):
    """
    Merge multiple CSV files based on matching Latin words.
    
    Args:
        input_files: List of paths to input CSV files (e.g., ['es-la_words.csv', 'fr-la_words.csv'])
        output_path: Path for the output merged CSV file
    """
    if len(input_files) < 2:
        print("Error: Need at least 2 input files to merge")
        sys.exit(1)
    
    # Read all files and store lang -> latin mappings
    all_file_data = []
    language_columns = []
    
    for file_path in input_files:
        file_dict = defaultdict(list)
        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            header = next(reader)  # Read header
            
            # Find which column has "la" as the header
            la_col_index = None
            for i, col_name in enumerate(header):
                if col_name.strip().lower() == 'la':
                    la_col_index = i
                    break
            
            if la_col_index is None:
                print(f"Error: Could not find 'la' column in {file_path}")
                print(f"Available columns: {header}")
                sys.exit(1)
            
            # Get the other column(s) - store all non-la columns
            other_columns = [header[i] for i in range(len(header)) if i != la_col_index]
            
            if len(other_columns) == 0:
                print(f"Error: File {file_path} only has 'la' column, need at least one other column")
                sys.exit(1)
            
            # Store the language column name (assuming single non-la column, or use first)
            lang_col = other_columns[0]
            language_columns.append(lang_col)
            
            for row in reader:
                if len(row) > la_col_index and len(row) > 0:
                    latin_word = row[la_col_index]
                    # Get the value from the first non-la column
                    lang_col_index = 0 if la_col_index != 0 else 1
                    if len(row) > lang_col_index:
                        lang_word = row[lang_col_index]
                        file_dict[latin_word].append(lang_word)
        
        all_file_data.append(file_dict)
        print(f"Loaded {file_path}: {len(file_dict)} unique Latin words (using column '{lang_col}' and 'la')")
    
    # Find Latin words that appear in ALL files
    # Start with Latin words from first file
    common_latin_words = set(all_file_data[0].keys())
    
    # Intersect with Latin words from all other files
    for file_dict in all_file_data[1:]:
        common_latin_words &= set(file_dict.keys())
    
    print(f"\nFound {len(common_latin_words)} Latin words common to all files")
    
    # Generate all combinations for matching Latin words
    matches = []
    seen_latin = set()  # Track Latin words we've already added
    
    for latin_word in sorted(common_latin_words):
        # Skip if we've already added this Latin word
        if latin_word in seen_latin:
            continue
        
        # Get all translations for this Latin word from each file
        translations_per_file = [all_file_data[i][latin_word] for i in range(len(input_files))]
        
        # Create all combinations (Cartesian product)
        for combination in product(*translations_per_file):
            # combination is a tuple like (es_word, fr_word, de_word, ...)
            # Put latin_word first, then the other language words
            matches.append([latin_word] + list(combination))
            # Only add the first combination for each Latin word to avoid duplicates
            seen_latin.add(latin_word)
            break  # Only take the first combination to ensure one row per Latin word
    
    # Write output file
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['la'] + language_columns)
        writer.writerows(matches)
    
    print(f"Created {len(matches)} matching entries (one per unique Latin word)")
    print(f"Output written to: {output_path}")


def main():
    if len(sys.argv) < 4:
        print("Usage: python merge_csv.py <file1.csv> <file2.csv> [file3.csv ...] <output.csv>")
        print("Example: python merge_csv.py es-la_words.csv fr-la_words.csv output.csv")
        print("Example: python merge_csv.py es-la_words.csv fr-la_words.csv de-la_words.csv output.csv")
        sys.exit(1)
    
    input_files = sys.argv[1:-1]  # All arguments except the last one
    output_path = sys.argv[-1]     # Last argument is the output file
    
    print(f"Merging {len(input_files)} files...")
    merge_csv_files(input_files, output_path)


if __name__ == "__main__":
    main()
