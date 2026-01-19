#!/usr/bin/env python3
"""
Script to translate Latin words to multiple Romance languages using Lewis lexicon definitions.
Reads Latin words from the Lewis lexicon, extracts English definitions, and translates to Romance languages.
Outputs results as a CSV file.
Uses the CLTK Lewis Elementary Lexicon for Latin->English, then Google Translate for English->Romance.
"""

from deep_translator import GoogleTranslator
import time
import sys
import csv
import os
import yaml
import re

def load_lewis_lexicon():
    """Load the Lewis Elementary Lexicon from CLTK data directory."""
    lexicon_file = os.path.expanduser('~/cltk_data/lat/lexicon/cltk_lat_lewis_elementary_lexicon/lewis.yaml')
    
    if not os.path.exists(lexicon_file):
        print("ERROR: Lewis lexicon not found at:", lexicon_file)
        print("Please ensure CLTK is installed and the lexicon is downloaded.")
        sys.exit(1)
    
    print("Loading Lewis lexicon...")
    with open(lexicon_file, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    
    print(f"Loaded {len(data)} Latin entries from Lewis lexicon\n")
    return data

def extract_english_concept(definition):
    """
    Extract a simple English concept from a Lewis lexicon definition.
    
    The Lewis definitions often have complex format like:
    "abdō ēre, didī, ditus, to put away, remove, set aside; to hide, conceal"
    "abolitio onis, f., an abolishing, abolition"
    
    We want to extract the main English meanings, skipping grammatical info.
    """
    if not definition or not isinstance(definition, str):
        return None
    
    # Remove macrons and special characters
    definition = definition.replace('ē', 'e').replace('ā', 'a').replace('ī', 'i').replace('ō', 'o').replace('ū', 'u')
    definition = definition.replace('ȳ', 'y').replace('ӯ', 'u').replace('ě', 'e').replace('ĕ', 'e')
    
    # List of grammatical markers to skip
    grammatical_markers = [
        r'\badj\b', r'\badv\b', r'\bn\b', r'\bm\b', r'\bf\b', r'\bv\b', r'\bprep\b', r'\bpraep\b',
        r'\bconj\b', r'\binterj\b', r'\bpron\b', r'\bnum\b', r'\bpartic\b', r'\bperf\b',
        r'\binf\b', r'\bimp\b', r'\bgen\b', r'\bdat\b', r'\bacc\b', r'\babl\b', r'\bvoc\b',
        r'\bnom\b', r'\bsing\b', r'\bplur\b', r'\bdim\b', r'\bcomp\b', r'\bsup\b', r'\bsuperl\b',
        r'\bfreq\b', r'\bintens\b', r'\bincept\b', r'\bdesid\b'
    ]
    
    # Common declension endings to skip
    declension_patterns = [
        r'\b[a-z]+onis\b', r'\b[a-z]+ae\b', r'\b[a-z]+is\b', r'\b[a-z]+us\b', 
        r'\b[a-z]+um\b', r'\b[a-z]+orum\b', r'\b[a-z]+arum\b', r'\b[a-z]+ium\b',
        r'\b[a-z]+em\b', r'\b[a-z]+i\b', r'\b[a-z]+o\b', r'\b[a-z]+a\b', r'\b[a-z]+e\b'
    ]
    
    # Try to find "to [verb]" patterns (most common for verbs)
    to_verbs = re.findall(r'\bto ([a-z][a-z\s]+?)(?:,|;|\.|$)', definition, re.IGNORECASE)
    if to_verbs:
        # Take the first "to verb" phrase and clean it
        concept = to_verbs[0].strip()
        # Remove any trailing descriptive phrases
        concept = re.split(r'\s+(?:in|on|at|from|with|by|through|toward)\s+', concept)[0]
        # Limit to 2-3 words max
        words = concept.split()[:3]
        return ' '.join(words)
    
    # Try to find patterns like "an [noun-ing]" or "a [noun]"
    gerund_match = re.search(r'\b(?:an?|the)\s+([a-z]+ing)\b', definition, re.IGNORECASE)
    if gerund_match:
        return gerund_match.group(1)
    
    # Try to find noun patterns like "a [noun], [description]" or "an [noun];"
    noun_match = re.search(r'\b(?:an?|the)\s+([a-z][a-z\s]+?)(?:,|;|\.|\|)', definition, re.IGNORECASE)
    if noun_match:
        concept = noun_match.group(1).strip()
        # Clean up and limit words
        words = concept.split()[:2]
        return ' '.join(words)
    
    # Split by common delimiters and look for actual English words
    parts = re.split(r'[,;.]', definition)
    
    for part in parts:
        part = part.strip()
        if not part:
            continue
        
        # Skip parts that are just the Latin word repeated
        first_word = part.split()[0] if part.split() else ""
        
        # Skip if it looks like grammatical info
        is_grammatical = False
        for marker in grammatical_markers:
            if re.search(marker, part, re.IGNORECASE):
                is_grammatical = True
                break
        if is_grammatical:
            continue
        
        # Skip if it looks like declension info
        is_declension = False
        for pattern in declension_patterns:
            # Only match if it's most of the content
            if re.search(pattern, part) and len(part.split()) <= 3:
                is_declension = True
                break
        if is_declension:
            continue
        
        # Skip parts starting with capitals (proper names) or parentheses
        if part[0].isupper() or part[0] == '(':
            continue
        
        # Skip if it's very short (likely abbreviation)
        if len(part) < 4:
            continue
        
        # Skip if it contains the original Latin word (like "abdo" in "abdo ere")
        words = part.lower().split()
        if len(words) > 0 and any(len(w) > 3 for w in words):
            # This looks like actual English content
            # Take first 2-3 words
            result_words = []
            for word in words:
                # Skip single letters and very short words
                if len(word) <= 2:
                    continue
                # Skip if looks like Latin declension
                if re.match(r'^[a-z]+(onis|ae|is|us|um|orum|arum|ium)$', word):
                    continue
                result_words.append(word)
                if len(result_words) >= 3:
                    break
            
            if result_words:
                result = ' '.join(result_words)
                # Final check: make sure it's not just repeating the Latin word
                if result and result not in definition[:20].lower():
                    return result
    
    return None

def translate_word(word, target_language):
    """
    Translate a single word to the target language using Google Translate.
    
    Args:
        word: Word to translate
        target_language: Target language code (e.g., 'fr', 'es', 'it', 'pt')
        
    Returns:
        Translated word or None if translation fails
    """
    try:
        translator = GoogleTranslator(source='en', target=target_language)
        translation = translator.translate(word.strip())
        return translation
            
    except Exception as e:
        print(f"Error translating '{word}' to {target_language}: {str(e)}", file=sys.stderr)
        return None

def translate_from_lewis(output_file='lewis_translations.csv', batch_size=10, only_common_words=True):
    """
    Translate all Latin words from Lewis lexicon to Romance languages.
    
    Args:
        output_file: Path to output CSV file
        batch_size: Number of translations before showing progress (default: 10)
        only_common_words: If True, skip proper nouns (words starting with capital letters)
    """
    # Define target languages in the desired order
    from collections import OrderedDict
    languages = OrderedDict([
        ('Spanish', 'es'),
        ('Portuguese', 'pt'),
        ('Galician', 'gl'),
        ('French', 'fr'),
        ('Catalan', 'ca'),
        ('Italian', 'it'),
        ('Corsican', 'co'),
        ('Romanian', 'ro')
    ])
    
    print(f"Writing to: {output_file}")
    print(f"Translation method: Lewis definitions → English concept → Romance languages")
    if only_common_words:
        print(f"Filtering: Common words only (excluding proper nouns)")
    print("-" * 50)
    
    # Load the Lewis lexicon
    lewis_data = load_lewis_lexicon()
    
    # Filter to only common words if requested
    if only_common_words:
        latin_words = [(k, v) for k, v in lewis_data.items() if k and k[0].islower()]
        print(f"Filtered to {len(latin_words)} common words (from {len(lewis_data)} total)\n")
    else:
        latin_words = list(lewis_data.items())
    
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
                    for idx, (word, _) in enumerate(latin_words):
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
    
    print(f"Total words to process: {len(latin_words)}")
    print(f"Already translated: {start_index}")
    print(f"Remaining to translate: {len(words_to_translate)}\n")
    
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
        skipped_no_definition = 0
        
        for i, (latin_word, definition) in enumerate(words_to_translate, start_index + 1):
            word_failed = False
            translations = {}
            
            # Step 1: Extract English concept from Lewis definition
            english_concept = extract_english_concept(definition)
            
            if not english_concept:
                skipped_no_definition += 1
                if skipped_no_definition <= 10:  # Only show first 10
                    print(f"[{i}/{len(latin_words)}] NO CONCEPT: {latin_word} - definition: {definition[:100]}...")
                continue
            
            translations['English'] = english_concept.lower()
            
            # Step 2: Translate English concept to each Romance language
            for lang_name, lang_code in languages.items():
                translation = translate_word(english_concept, lang_code)
                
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
                    print(f"  Last: {latin_word.lower()} → {translations['English']}")
                    print(f"    ES: {translations.get('Spanish', 'FAILED')}, PT: {translations.get('Portuguese', 'FAILED')}, GL: {translations.get('Galician', 'FAILED')}")
                    print(f"    FR: {translations.get('French', 'FAILED')}, CA: {translations.get('Catalan', 'FAILED')}, IT: {translations.get('Italian', 'FAILED')}")
                    print(f"    CO: {translations.get('Corsican', 'FAILED')}, RO: {translations.get('Romanian', 'FAILED')}")
            else:
                failed += 1
                print(f"[{i}/{len(latin_words)}] SKIPPED: {latin_word} (translation failed)")
    
    print("\n" + "-" * 50)
    print(f"Translation complete!")
    print(f"Successfully translated in this session: {successful}")
    print(f"Skipped (failed translation) in this session: {failed}")
    print(f"Skipped (no extractable definition): {skipped_no_definition}")
    print(f"Total words now in output file: {start_index + successful}")
    print(f"Results saved to: {output_file}")

if __name__ == "__main__":
    # Check command line arguments
    output_file = 'lewis_translations.csv'
    only_common = True
    
    if len(sys.argv) > 1:
        if sys.argv[1] in ['-h', '--help']:
            print("Usage: python translate-lewis-lexicon.py [output_file] [--all]")
            print("\nExample:")
            print("  python translate-lewis-lexicon.py                    # Common words only")
            print("  python translate-lewis-lexicon.py translations.csv   # Specify output file")
            print("  python translate-lewis-lexicon.py --all              # Include proper nouns")
            print("\nOutput: CSV file with columns: concept (English), latin, spanish, portuguese, galician, french, catalan, italian, corsican, romanian")
            print("\nFeatures:")
            print("  - Automatic resume on restart (continues from last translated word)")
            print("  - Uses Lewis lexicon definitions directly (no Google Translate for Latin)")
            print("  - Default: excludes proper nouns (names, places)")
            sys.exit(0)
        
        if '--all' in sys.argv:
            only_common = False
        
        # Get output filename if provided
        for arg in sys.argv[1:]:
            if not arg.startswith('--') and arg.endswith('.csv'):
                output_file = arg
                break
    
    translate_from_lewis(output_file=output_file, only_common_words=only_common)
