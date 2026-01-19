#!/usr/bin/env python3
"""
Script to translate Latin words to multiple Romance languages.
Reads a text file with one Latin word per line and translates to French, Spanish, Italian, and Portuguese.
Outputs results as a CSV file.
Uses Google Translate via the deep-translator library.
ENHANCED: Uses CLTK to lemmatize Latin words before translation (converts inflected forms to dictionary headwords).
"""

from deep_translator import GoogleTranslator
import time
import sys
import csv
import os

# CLTK imports - will be used if available
CLTK_AVAILABLE = False
CLTK_NLP = None
try:
    from cltk import NLP
    # Initialize the NLP pipeline for Latin
    CLTK_NLP = NLP(language="lat")
    CLTK_AVAILABLE = True
    print("CLTK detected - lemmatization enabled")
except ImportError:
    print("CLTK not installed - lemmatization disabled")
    print("To enable lemmatization: pip install cltk")
except Exception as e:
    print(f"CLTK found but could not initialize: {e}")
    print("You may need to download Latin models:")
    print("  from cltk.data.fetch import FetchCorpus")
    print("  corpus_downloader = FetchCorpus(language='lat')")
    print("  corpus_downloader.import_corpus('lat_models_cltk')")

def lemmatize_latin(word):
    """
    Lemmatize a Latin word using CLTK (convert to dictionary headword/infinitive form).
    If CLTK is not available, returns the word unchanged.
    
    Args:
        word: Latin word to lemmatize
        
    Returns:
        Lemmatized word or original word if lemmatization fails/unavailable
    """
    if not CLTK_AVAILABLE or CLTK_NLP is None:
        return word
    
    try:
        # CLTK 1.5.0 uses the NLP pipeline
        doc = CLTK_NLP.analyze(text=word.lower())
        
        # Get the lemma from the first word
        if doc.words and len(doc.words) > 0:
            lemma = doc.words[0].lemma
            if lemma and lemma != word.lower():
                return lemma
    except Exception as e:
        print(f"Lemmatization failed for '{word}': {str(e)}", file=sys.stderr)
    
    return word

def translate_word(word, target_language, use_lemmatization=True):
    """
    Translate a single Latin word to the target language using Google Translate.
    
    Args:
        word: Latin word to translate
        target_language: Target language code (e.g., 'fr', 'es', 'it', 'pt')
        use_lemmatization: Whether to lemmatize the word first (default: True)
        
    Returns:
        Translated word or None if translation fails
    """
    try:
        # Lemmatize first if enabled
        word_to_translate = word.strip()
        if use_lemmatization and CLTK_AVAILABLE:
            lemmatized = lemmatize_latin(word_to_translate)
            if lemmatized != word_to_translate.lower():
                print(f"  Lemmatized: {word_to_translate} → {lemmatized}", file=sys.stderr)
                word_to_translate = lemmatized
        
        translator = GoogleTranslator(source='la', target=target_language)
        translation = translator.translate(word_to_translate)
        return translation
            
    except Exception as e:
        print(f"Error translating '{word}' to {target_language}: {str(e)}", file=sys.stderr)
        return None

def translate_file(input_file, output_file=None, batch_size=10, use_lemmatization=True):
    """
    Translate all Latin words in a file to French, Spanish, Italian, and Portuguese.
    
    Args:
        input_file: Path to input file with Latin words (one per line)
        output_file: Path to output CSV file (optional, defaults to input_file_translations.csv)
        batch_size: Number of translations before showing progress (default: 10)
        use_lemmatization: Whether to use CLTK lemmatization (default: True)
    """
    # Set default output filename if not provided
    if output_file is None:
        output_file = input_file.rsplit('.', 1)[0] + '_translations.csv'
    
    # Define target languages in the desired order
    from collections import OrderedDict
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
    print(f"Lemmatization: {'ENABLED' if (use_lemmatization and CLTK_AVAILABLE) else 'DISABLED'}")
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
                    translation = translate_word(latin_word, lang_code, use_lemmatization)
                    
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
        print("Usage: python translate-latin-with-cltk.py <input_file> [output_file] [--no-lemmatization]")
        print("\nExample:")
        print("  python translate-latin-with-cltk.py latin_words.txt")
        print("  python translate-latin-with-cltk.py latin_words.txt translations.csv")
        print("  python translate-latin-with-cltk.py latin_words.txt --no-lemmatization")
        print("\nOutput: CSV file with columns: concept (English), latin, spanish, portuguese, galician, french, catalan, italian, corsican, romanian")
        print("\nFeatures:")
        print("  - Automatic resume on restart (continues from last translated word)")
        print("  - CLTK lemmatization (converts inflected forms like 'terreo' to 'terrere')")
        print("  - Use --no-lemmatization flag to disable lemmatization")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = None
    use_lemmatization = True
    
    # Parse remaining arguments
    for arg in sys.argv[2:]:
        if arg == '--no-lemmatization':
            use_lemmatization = False
        elif not arg.startswith('--'):
            output_file = arg
    
    translate_file(input_file, output_file, use_lemmatization=use_lemmatization)
