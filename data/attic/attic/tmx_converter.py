from lxml import etree
import csv
import sys
import os

def clean_tmx_file(input_file, output_file):
    """Remove invalid XML characters from TMX file"""
    print(f"Reading {input_file}...")
    
    def is_valid_xml_char(char):
        codepoint = ord(char)
        return (
            codepoint == 0x9 or
            codepoint == 0xA or
            codepoint == 0xD or
            (0x20 <= codepoint <= 0xD7FF) or
            (0xE000 <= codepoint <= 0xFFFD) or
            (0x10000 <= codepoint <= 0x10FFFF)
        )
    
    with open(input_file, 'r', encoding='utf-8', errors='ignore') as f_in:
        content = f_in.read()
    
    print(f"File size: {len(content)} characters")
    
    cleaned = ''.join(char for char in content if is_valid_xml_char(char))
    
    removed = len(content) - len(cleaned)
    print(f"Removed {removed} invalid characters")
    
    with open(output_file, 'w', encoding='utf-8') as f_out:
        f_out.write(cleaned)
    
    print(f"Cleaned file saved to {output_file}")

def is_valid_word(text):
    """Check if text is a valid single word - only letters and internal hyphens"""
    text = text.strip()
    
    # Reject if empty
    if not text:
        return False
    
    # Reject if contains spaces
    if ' ' in text:
        return False
    
    # Reject if starts or ends with hyphen
    if text.startswith('-') or text.endswith('-'):
        return False
    
    # Reject if contains digits
    if any(char.isdigit() for char in text):
        return False
    
    # Reject if has uppercase in the middle (suggests concatenation)
    if len(text) > 1 and any(char.isupper() for char in text[1:]):
        return False
    
    # Allow letters, hyphens, and common Romance language characters
    allowed_chars = set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-'
                       'àáâãäåæçèéêëìíîïðñòóôõöøùúûüýþÿœ'
                       'ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞŸŒ'
                       'ąćęłńóśźżĄĆĘŁŃÓŚŹŻ')
    
    if not all(char in allowed_chars for char in text):
        return False
    
    # Must contain at least one letter
    if not any(char.isalpha() for char in text):
        return False
    
    # Reject very short words
    if len(text) < 2:
        return False
    
    # Reject very long words
    if len(text) > 20:
        return False
    
    # Reject if has multiple consecutive hyphens
    if '--' in text:
        return False
    
    return True

def get_language_codes(tmx_file):
    """Extract the two language codes from the TMX file"""
    try:
        tree = etree.parse(tmx_file)
        # Get all unique language codes
        lang_codes = set()
        for tuv in tree.xpath('//tuv')[:100]:  # Sample first 100
            lang = tuv.get('{http://www.w3.org/XML/1998/namespace}lang')
            if lang:
                lang_codes.add(lang)
        
        lang_list = sorted(list(lang_codes))
        if len(lang_list) == 2:
            return lang_list[0], lang_list[1]
        else:
            print(f"Warning: Found {len(lang_list)} language codes: {lang_list}")
            if len(lang_list) >= 2:
                return lang_list[0], lang_list[1]
    except Exception as e:
        print(f"Error detecting languages: {e}")
    
    return None, None

def extract_word_pairs(tmx_file, output_csv, lang1=None, lang2=None):
    """Extract single-word pairs from TMX file"""
    
    print(f"Parsing {tmx_file}...")
    
    try:
        tree = etree.parse(tmx_file)
    except etree.XMLSyntaxError as e:
        print(f"XML parsing error: {e}")
        return
    
    print("File parsed successfully!")
    
    # Auto-detect languages if not provided
    if not lang1 or not lang2:
        detected_lang1, detected_lang2 = get_language_codes(tmx_file)
        lang1 = lang1 or detected_lang1
        lang2 = lang2 or detected_lang2
    
    if not lang1 or not lang2:
        print("Error: Could not determine language codes")
        return
    
    print(f"Extracting pairs for languages: {lang1} and {lang2}")
    
    word_pairs = []
    tu_count = 0
    
    for tu in tree.xpath('//tu'):
        tu_count += 1
        if tu_count % 10000 == 0:
            print(f"Processed {tu_count} translation units...")
        
        segments = {}
        
        for tuv in tu.xpath('.//tuv'):
            lang = tuv.get('{http://www.w3.org/XML/1998/namespace}lang')
            seg_text = tuv.xpath('.//seg/text()')
            
            if seg_text:
                text = seg_text[0].strip()
                segments[lang] = text
        
        # Check if we have both languages and both are valid single words
        if lang1 in segments and lang2 in segments:
            text1 = segments[lang1]
            text2 = segments[lang2]
            
            if is_valid_word(text1) and is_valid_word(text2):
                word_pairs.append((text1, text2))
    
    print(f"Total translation units: {tu_count}")
    print(f"Valid word pairs found: {len(word_pairs)}")
    
    # Remove duplicates
    seen = set()
    unique_pairs = []
    for pair in word_pairs:
        if pair not in seen:
            seen.add(pair)
            unique_pairs.append(pair)
    
    print(f"Unique pairs: {len(unique_pairs)}")
    
    # Write to CSV
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([lang1, lang2])
        writer.writerows(unique_pairs)
    
    print(f"Saved to {output_csv}")

def process_tmx(input_tmx, output_csv=None, lang1=None, lang2=None):
    """Complete pipeline: clean and extract"""
    # Auto-generate output filename if not provided
    if output_csv is None:
        base_name = os.path.splitext(input_tmx)[0]
        output_csv = f"{base_name}_words.csv"
    
    clean_file = input_tmx.replace('.tmx', '-clean.tmx')
    
    print(f"Processing {input_tmx}...")
    clean_tmx_file(input_tmx, clean_file)
    print("\nExtracting word pairs...")
    extract_word_pairs(clean_file, output_csv, lang1, lang2)
    print(f"Done! Output saved to {output_csv}\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python tmx_converter.py <input.tmx> [output.csv]")
        print("Example: python tmx_converter.py es-la.tmx")
        print("Example: python tmx_converter.py es-la.tmx spanish_latin.csv")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    if not os.path.exists(input_file):
        print(f"Error: File '{input_file}' not found")
        sys.exit(1)
    
    process_tmx(input_file, output_file)
