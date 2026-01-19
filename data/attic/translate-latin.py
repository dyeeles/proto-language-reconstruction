#!/usr/bin/env python3
"""
Script to translate Latin words to multiple Romance languages.
Reads a text file with one Latin word per line and translates to French, Spanish, Italian, and Portuguese.
Outputs results as a CSV file.
Uses Google Translate via the deep-translator library.
"""

from deep_translator import GoogleTranslator
import time
import sys
import csv

def translate_word(word, target_language):
    """
    Translate a single Latin word to the target language using Google Translate.
    
    Args:
        word: Latin word to translate
        target_language: Target language code (e.g., 'fr', 'es', 'it', 'pt')
        
    Returns:
        Translated word or None if translation fails
    """
    try:
        translator = GoogleTranslator(source='la', target=target_language)
        translation = translator.translate(word.strip())
        return translation
            
    except Exception as e:
        print(f"Error translating '{word}' to {target_language}: {str(e)}", file=sys.stderr)
        return None

def translate_file(input_file, output_file=None, batch_size=10):
    """
    Translate all Latin words in a file to French, Spanish, Italian, and Portuguese.
    
    Args:
        input_file: Path to input file with Latin words (one per line)
        output_file: Path to output CSV file (optional, defaults to input_file_translations.csv)
        batch_size: Number of translations before showing progress (default: 10)
    """
    # Set default output filename if not provided
    if output_file is None:
        output_file = input_file.rsplit('.', 1)[0] + '_translations.csv'
    
    # Define target languages in the desired order
    from collections import OrderedDict
    import os
    languages = OrderedDict([
        ('English', 'en'),
        ('Spanish', 'es'),
        ('Portuguese', 'pt'),
        ('Galician', 'gl'),
        ('French', 'fr'),
        ('Catalan', 'ca'),
        ('Italian', 'it'),
        ('Corsican', 'co'),
        ('Romanian', 'ro')
    ])
    
    print(f"Reading from: {input_file}")
    print(f"Writing to: {output_file}")
    print("-" * 50)
    
    try:
        # Read all words from input file
        with open(input_file, 'r', encoding='utf-8') as f:
            latin_words = [line.strip() for line in f if line.strip()]
        
        # Check for existing translations and resume if file exists
        file_exists = os.path.exists(output_file)
        start_index = 0
        
        if file_exists:
            print(f"Found existing output file. Checking last translated word...")
            try:
                with open(output_file, 'r', encoding='utf-8') as csvfile:
                    reader = csv.reader(csvfile)
                    next(reader, None)  # Skip header
                    last_latin_word = None
                    for row in reader:
                        if len(row) >= 2:  # Make sure row has at least concept and latin columns
                            last_latin_word = row[1].strip().lower()  # Get latin word (column index 1)
                    
                    if last_latin_word:
                        # Find where this word is in the input list
                        for idx, word in enumerate(latin_words):
                            if word.lower() == last_latin_word:
                                start_index = idx + 1  # Start from next word
                                break
                        print(f"Last translated word: '{last_latin_word}'")
                        print(f"Resuming from position {start_index + 1}...")
            except Exception as e:
                print(f"Warning: Could not read existing file: {e}")
                print("Starting fresh translation...")
                file_exists = False
                start_index = 0
        
        # Get words to translate starting from where we left off
        words_to_translate = latin_words[start_index:]
        
        print(f"Total words in input: {len(latin_words)}")
        print(f"Already translated: {start_index}")
        print(f"Remaining to translate: {len(words_to_translate)}")
        print(f"Translating to: {', '.join(languages.keys())}\n")
        
        if len(words_to_translate) == 0:
            print("All words have already been translated!")
            return
        
        # Open CSV file for writing (append if exists, write with header if new)
        mode = 'a' if file_exists else 'w'
        with open(output_file, mode, encoding='utf-8', newline='') as csvfile:
            writer = csv.writer(csvfile)
            
            # Write header only if this is a new file
            if not file_exists:
                writer.writerow(['concept', 'latin', 'spanish', 'portuguese', 'galician', 'french', 'catalan', 'italian', 'corsican', 'romanian'])
            
            # Translate each word to all languages
            successful = 0
            failed = 0
            
            for i, latin_word in enumerate(words_to_translate, start_index + 1):
                word_failed = False
                translations = {}
                
                # Translate to each language (including English for concept)
                for lang_name, lang_code in languages.items():
                    translation = translate_word(latin_word, lang_code)
                    
                    if translation:
                        translation_lower = translation.lower()
                        translations[lang_name] = translation_lower
                    else:
                        word_failed = True
                        break  # Stop translating this word if any translation fails
                    
                    # Small delay between translations
                    time.sleep(0.1)
                
                # Only write row if all translations succeeded
                if not word_failed:
                    # Row format: concept (English), latin, spanish, portuguese, galician, french, catalan, italian, corsican, romanian
                    row = [
                        translations['English'],    # concept column
                        latin_word.lower(),         # latin
                        translations['Spanish'],
                        translations['Portuguese'],
                        translations['Galician'],
                        translations['French'],
                        translations['Catalan'],
                        translations['Italian'],
                        translations['Corsican'],
                        translations['Romanian']
                    ]
                    writer.writerow(row)
                    successful += 1
                    
                    # Show progress every batch_size translations
                    if (i - start_index) % batch_size == 0:
                        print(f"Progress: {i}/{len(latin_words)} ({i*100//len(latin_words)}%)")
                        print(f"  Last: {latin_word.lower()} ({translations['English']})")
                        print(f"    ES: {translations.get('Spanish', 'FAILED')}, PT: {translations.get('Portuguese', 'FAILED')}, GL: {translations.get('Galician', 'FAILED')}")
                        print(f"    FR: {translations.get('French', 'FAILED')}, CA: {translations.get('Catalan', 'FAILED')}, IT: {translations.get('Italian', 'FAILED')}")
                        print(f"    CO: {translations.get('Corsican', 'FAILED')}, RO: {translations.get('Romanian', 'FAILED')}")
                else:
                    failed += 1
                    print(f"[{i}/{len(latin_words)}] SKIPPED: {latin_word} (translation failed)")
        
        print("\n" + "-" * 50)
        print(f"Translation complete!")
        print(f"Successfully translated in this session: {successful}")
        print(f"Skipped (failed) in this session: {failed}")
        print(f"Total words now in output file: {start_index + successful}")
        print(f"Results saved to: {output_file}")
        
    except FileNotFoundError:
        print(f"Error: File '{input_file}' not found!", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {str(e)}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    # Check command line arguments
    if len(sys.argv) < 2:
        print("Usage: python latin_to_french_translator.py <input_file> [output_file]")
        print("\nExample:")
        print("  python latin_to_french_translator.py latin_words.txt")
        print("  python latin_to_french_translator.py latin_words.txt translations.csv")
        print("\nOutput: CSV file with columns: concept (English), latin, spanish, portuguese, galician, french, catalan, italian, corsican, romanian")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    translate_file(input_file, output_file)
