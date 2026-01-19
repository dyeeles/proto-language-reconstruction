#!/usr/bin/env python3
"""
Script to translate Latin words to multiple Romance languages with cognate preference.
Designed for tracking etymological evolution from Latin to Romance languages.
Prioritizes cognate forms over functional synonyms.

Uses the CLTK Lewis Elementary Lexicon for Latin definitions and Google Translate.
"""

from deep_translator import GoogleTranslator
import time
import sys
import csv
import os
import yaml
import re
from difflib import SequenceMatcher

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

def string_similarity(s1, s2):
    """Calculate similarity between two strings (0.0 to 1.0)."""
    s1 = s1.lower()
    s2 = s2.lower()
    return SequenceMatcher(None, s1, s2).ratio()

def extract_all_english_meanings(definition):
    """
    Extract ALL possible English meanings from a Lewis definition.
    Returns a list of possible meanings.
    """
    if not definition or not isinstance(definition, str):
        return []
    
    # Remove macrons and special characters
    definition = definition.replace('ē', 'e').replace('ā', 'a').replace('ī', 'i').replace('ō', 'o').replace('ū', 'u')
    definition = definition.replace('ȳ', 'y').replace('ӯ', 'u').replace('ě', 'e').replace('ĕ', 'e')
    
    meanings = []
    
    # Special handling for participles: "P. of [verb], [meaning], [meaning]"
    # Example: "abditus adj. P. of abdo, hidden, concealed, secret"
    participle_match = re.search(r'P\.\s+of\s+[a-z]+,\s*([a-z][^:]+?)(?::|;|\.|$)', definition, re.IGNORECASE)
    if participle_match:
        # Get everything after "P. of [verb],"
        meanings_text = participle_match.group(1)
        # Split by commas to get individual meanings
        parts = [p.strip() for p in meanings_text.split(',')]
        for part in parts[:3]:  # Take first 3 meanings
            # Clean up each meaning
            words = part.split()
            if words and len(words[0]) > 2:
                meanings.append(words[0])  # Just take the first word (the adjective/participle)
    
    # Extract all "to [verb]" patterns
    to_verbs = re.findall(r'\bto ([a-z][a-z\s]+?)(?:,|;|\.|:)', definition, re.IGNORECASE)
    for verb in to_verbs:
        verb = verb.strip()
        # Remove common trailing phrases
        verb = re.split(r'\s+(?:in|on|at|from|with|by|through|toward|away|off|out|up|down)\s+', verb)[0]
        # Take first 2 words max for verbs
        words = verb.split()[:2]
        if words and len(words[0]) > 2:
            meanings.append(' '.join(words))
    
    # Extract gerunds "an [verb-ing]" or "a [noun-ing]"
    gerunds = re.findall(r'\b(?:an?|the)\s+([a-z]+ing)\b', definition, re.IGNORECASE)
    meanings.extend(gerunds)
    
    # Extract simple adjectives/nouns after markers
    # Pattern: "adj., [meaning], [meaning]" or "adv., [meaning]"
    marker_match = re.search(r'(?:adj|adv|n|m|f)\.,\s*([a-z][^.:;]+)', definition, re.IGNORECASE)
    if marker_match:
        meanings_text = marker_match.group(1)
        parts = [p.strip() for p in meanings_text.split(',')]
        for part in parts[:3]:
            words = part.split()
            if words and len(words[0]) > 2:
                # Skip if it looks like grammatical info
                if not re.match(r'^(of|with|by|in|on|at|from)\s', part):
                    meanings.append(words[0])
    
    # Extract nouns "a/an/the [noun]"
    nouns = re.findall(r'\b(?:an?|the)\s+([a-z][a-z\s]+?)(?:,|;|\.)', definition, re.IGNORECASE)
    for noun in nouns:
        noun = noun.strip()
        words = noun.split()[:2]
        if words and len(words[0]) > 3:
            meanings.append(' '.join(words))
    
    # Clean up meanings
    cleaned_meanings = []
    for meaning in meanings:
        meaning = meaning.strip()
        # Skip if it's too short
        if len(meaning) < 3:
            continue
        # Skip if contains numbers
        if any(char.isdigit() for char in meaning):
            continue
        # Skip common grammatical abbreviations
        if re.search(r'^(adj|adv|prep|conj|perf|sup|dim|comp|gen|dat|acc|abl|nom|voc|sing|plur|m|f|n)\b', meaning, re.IGNORECASE):
            continue
        # Skip if it looks like a declension ending pattern
        if re.match(r'^[a-z]+(onis|ae|is|us|um|orum|arum|ium|em|i|o|a|e)$', meaning):
            continue
        # Skip very common words that are likely not meanings
        if meaning in ['see', 'of', 'by', 'with', 'from', 'the', 'an', 'a']:
            continue
        cleaned_meanings.append(meaning.lower())
    
    # Remove duplicates while preserving order
    seen = set()
    unique_meanings = []
    for m in cleaned_meanings:
        if m not in seen:
            seen.add(m)
            unique_meanings.append(m)
    
    return unique_meanings

def choose_best_cognate(latin_word, meanings):
    """
    Choose the English meaning most similar to the Latin word (likely a cognate).
    
    Args:
        latin_word: Original Latin word
        meanings: List of possible English meanings
        
    Returns:
        Best matching meaning, or None if no good matches
    """
    if not meanings:
        return None
    
    # Calculate similarity scores
    scored_meanings = []
    for meaning in meanings:
        # Compare with the first word of the meaning
        first_word = meaning.split()[0]
        similarity = string_similarity(latin_word, first_word)
        scored_meanings.append((meaning, similarity))
    
    # Sort by similarity (highest first)
    scored_meanings.sort(key=lambda x: x[1], reverse=True)
    
    # If the best match has decent similarity (>0.4), use it
    best_meaning, best_score = scored_meanings[0]
    
    # Lower threshold for longer words (they're more likely to be real cognates)
    threshold = 0.3 if len(latin_word) > 6 else 0.4
    
    if best_score >= threshold:
        return best_meaning
    
    # Otherwise, just return the first meaning
    return meanings[0]

def check_romance_cognate(latin_word, target_language):
    """
    Try to find a Romance language cognate by translating the Latin word directly.
    If the result is similar to the Latin, it's likely a cognate.
    
    Returns: (translation, is_likely_cognate)
    """
    try:
        translator = GoogleTranslator(source='la', target=target_language)
        translation = translator.translate(latin_word.strip())
        
        if translation:
            # Check if translation is similar to Latin word (likely cognate)
            similarity = string_similarity(latin_word, translation)
            is_cognate = similarity > 0.5  # If >50% similar, likely a cognate
            return translation.lower(), is_cognate
        
    except Exception:
        pass
    
    return None, False

def translate_word(word, target_language):
    """
    Translate a word to the target language using Google Translate.
    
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

def translate_from_lewis(output_file='lewis_cognate_translations.csv', batch_size=10, only_common_words=True):
    """
    Translate all Latin words from Lewis lexicon to Romance languages.
    Prioritizes cognates for etymological tracking.
    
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
    print(f"Translation method: Cognate-prioritized etymology tracking")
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
                    if len(row) >= 2:
                        last_latin_word = row[1].strip().lower()
                
                if last_latin_word:
                    for idx, (word, _) in enumerate(latin_words):
                        if word.lower() == last_latin_word:
                            start_index = idx + 1
                            break
                    print(f"Last translated word: '{last_latin_word}'")
                    print(f"Resuming from position {start_index + 1}...")
        except Exception as e:
            print(f"Warning: Could not read existing file: {e}")
            print("Starting fresh translation...")
            file_exists = False
            start_index = 0
    
    words_to_translate = latin_words[start_index:]
    
    print(f"Total words to process: {len(latin_words)}")
    print(f"Already translated: {start_index}")
    print(f"Remaining to translate: {len(words_to_translate)}\n")
    
    if len(words_to_translate) == 0:
        print("All words have already been translated!")
        return
    
    # Open CSV file for writing
    mode = 'a' if file_exists else 'w'
    with open(output_file, mode, encoding='utf-8', newline='') as csvfile:
        writer = csv.writer(csvfile)
        
        if not file_exists:
            writer.writerow(['concept', 'latin', 'spanish', 'portuguese', 'galician', 'french', 'catalan', 'italian', 'corsican', 'romanian'])
        
        successful = 0
        failed = 0
        skipped_no_definition = 0
        used_cognate_method = 0
        
        for i, (latin_word, definition) in enumerate(words_to_translate, start_index + 1):
            translations = {}
            
            # Step 1: Try to find Romance cognates directly from Latin
            cognate_found = False
            temp_translations = {}
            
            for lang_name, lang_code in languages.items():
                translation, is_cognate = check_romance_cognate(latin_word, lang_code)
                if translation and is_cognate:
                    temp_translations[lang_name] = translation
                    cognate_found = True
                time.sleep(0.1)
            
            # Step 2: Extract English meanings from Lewis definition
            all_meanings = extract_all_english_meanings(definition)
            
            if not all_meanings and not cognate_found:
                skipped_no_definition += 1
                if skipped_no_definition <= 10:
                    print(f"[{i}/{len(latin_words)}] NO CONCEPT: {latin_word} - definition: {definition[:80]}...")
                continue
            
            # Step 3: Choose best English meaning (prefer cognate-like)
            english_concept = choose_best_cognate(latin_word, all_meanings) if all_meanings else latin_word
            translations['English'] = english_concept.lower() if english_concept else latin_word.lower()
            
            # Step 4: For languages where we found cognates, use those. Otherwise translate from English.
            word_failed = False
            
            for lang_name, lang_code in languages.items():
                if lang_name in temp_translations:
                    # Use the cognate we found
                    translations[lang_name] = temp_translations[lang_name]
                    used_cognate_method += 1
                else:
                    # Translate from English
                    translation = translate_word(english_concept if english_concept else latin_word, lang_code)
                    
                    if translation:
                        translations[lang_name] = translation.lower()
                    else:
                        word_failed = True
                        break
                    
                    time.sleep(0.1)
            
            # Write row if all translations succeeded
            if not word_failed:
                row = [
                    translations['English'],
                    latin_word.lower(),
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
                
                if (i - start_index) % batch_size == 0:
                    cognate_marker = " [COGNATE]" if cognate_found else ""
                    print(f"Progress: {i}/{len(latin_words)} ({i*100//len(latin_words)}%)")
                    print(f"  Last: {latin_word.lower()} → {translations['English']}{cognate_marker}")
                    print(f"    ES: {translations.get('Spanish', 'FAILED')}, PT: {translations.get('Portuguese', 'FAILED')}, GL: {translations.get('Galician', 'FAILED')}")
                    print(f"    FR: {translations.get('French', 'FAILED')}, CA: {translations.get('Catalan', 'FAILED')}, IT: {translations.get('Italian', 'FAILED')}")
                    print(f"    CO: {translations.get('Corsican', 'FAILED')}, RO: {translations.get('Romanian', 'FAILED')}")
            else:
                failed += 1
                print(f"[{i}/{len(latin_words)}] SKIPPED: {latin_word} (translation failed)")
    
    print("\n" + "-" * 50)
    print(f"Translation complete!")
    print(f"Successfully translated in this session: {successful}")
    print(f"Used direct cognate method: {used_cognate_method} times")
    print(f"Skipped (failed translation) in this session: {failed}")
    print(f"Skipped (no extractable definition): {skipped_no_definition}")
    print(f"Total words now in output file: {start_index + successful}")
    print(f"Results saved to: {output_file}")

if __name__ == "__main__":
    output_file = 'lewis_cognate_translations.csv'
    only_common = True
    
    if len(sys.argv) > 1:
        if sys.argv[1] in ['-h', '--help']:
            print("Usage: python translate-lewis-cognate.py [output_file] [--all]")
            print("\nExample:")
            print("  python translate-lewis-cognate.py                    # Common words only")
            print("  python translate-lewis-cognate.py translations.csv   # Specify output file")
            print("  python translate-lewis-cognate.py --all              # Include proper nouns")
            print("\nOutput: CSV file with columns: concept (English), latin, spanish, portuguese, galician, french, catalan, italian, corsican, romanian")
            print("\nFeatures:")
            print("  - Prioritizes cognates over synonyms for etymological tracking")
            print("  - Automatic resume on restart")
            print("  - Uses Lewis lexicon definitions")
            sys.exit(0)
        
        if '--all' in sys.argv:
            only_common = False
        
        for arg in sys.argv[1:]:
            if not arg.startswith('--') and arg.endswith('.csv'):
                output_file = arg
                break
    
    translate_from_lewis(output_file=output_file, only_common_words=only_common)
