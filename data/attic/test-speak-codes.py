#!/usr/bin/env python3
"""Test which Romance language codes work with espeak."""

from phonemizer import phonemize

test_codes = {
    'latin': ['la', 'lat'],
    'spanish': ['es', 'es-es', 'spa'],
    'portuguese': ['pt', 'pt-pt', 'pt-br', 'por'],
    'galician': ['gl', 'glg'],
    'french': ['fr', 'fr-fr', 'fra'],
    'catalan': ['ca', 'cat'],
    'italian': ['it', 'ita'],
    'corsican': ['co', 'cos'],
    'romanian': ['ro', 'ron'],
    'occitan': ['oc', 'oci'],
    'sardinian': ['sc', 'srd'],
}

test_word = "hello"

print("Testing espeak language codes:\n")

for lang, codes in test_codes.items():
    print(f"{lang.upper()}:")
    for code in codes:
        try:
            result = phonemize([test_word], language=code, backend='espeak', strip=True)
            print(f"  ✓ {code:8s} works: {result}")
        except Exception as e:
            print(f"  ✗ {code:8s} failed: {str(e)[:60]}")
    print()
