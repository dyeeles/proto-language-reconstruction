"""
Phoneme vocabulary and processing utilities for IPA transcriptions.
"""

import re
from collections import Counter
from typing import List, Dict, Set


class PhonemeVocab:
    """Handles phoneme vocabulary creation and encoding/decoding."""
    
    def __init__(self):
        self.phoneme2idx = {}
        self.idx2phoneme = {}
        self.special_tokens = {
            '<PAD>': 0,
            '<SOS>': 1,  # Start of sequence
            '<EOS>': 2,  # End of sequence
            '<UNK>': 3   # Unknown phoneme
        }
        self.vocab_size = len(self.special_tokens)
        
    def build_vocab(self, phoneme_sequences: List[List[str]]):
        """Build vocabulary from phoneme sequences."""
        # Count all phonemes
        phoneme_counter = Counter()
        for seq in phoneme_sequences:
            phoneme_counter.update(seq)
        
        # Start with special tokens
        self.phoneme2idx = self.special_tokens.copy()
        self.idx2phoneme = {v: k for k, v in self.special_tokens.items()}
        
        # Add phonemes in frequency order
        idx = len(self.special_tokens)
        for phoneme, _ in phoneme_counter.most_common():
            if phoneme not in self.phoneme2idx:
                self.phoneme2idx[phoneme] = idx
                self.idx2phoneme[idx] = phoneme
                idx += 1
        
        self.vocab_size = len(self.phoneme2idx)
        print(f"Built vocabulary with {self.vocab_size} phonemes")
        print(f"Top 20 phonemes: {list(phoneme_counter.most_common(20))}")
        
    def encode(self, phoneme_seq: List[str], add_eos: bool = True) -> List[int]:
        """Convert phoneme sequence to indices."""
        indices = [self.phoneme2idx.get(p, self.phoneme2idx['<UNK>']) 
                   for p in phoneme_seq]
        if add_eos:
            indices.append(self.phoneme2idx['<EOS>'])
        return indices
    
    def decode(self, indices: List[int], remove_special: bool = True) -> List[str]:
        """Convert indices back to phoneme sequence."""
        phonemes = [self.idx2phoneme.get(idx, '<UNK>') for idx in indices]
        if remove_special:
            # Remove special tokens
            phonemes = [p for p in phonemes 
                       if p not in self.special_tokens.keys()]
        return phonemes
    
    def save(self, filepath: str):
        """Save vocabulary to file."""
        import json
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump({
                'phoneme2idx': self.phoneme2idx,
                'vocab_size': self.vocab_size
            }, f, ensure_ascii=False, indent=2)
    
    def load(self, filepath: str):
        """Load vocabulary from file."""
        import json
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
            self.phoneme2idx = data['phoneme2idx']
            self.idx2phoneme = {int(v): k for k, v in self.phoneme2idx.items()}
            self.vocab_size = data['vocab_size']


def tokenize_ipa(ipa_string: str) -> List[str]:
    """
    Tokenize IPA string into individual phonemes.
    Handles multi-character IPA symbols properly.
    """
    # Remove stress markers and syllable boundaries
    ipa_string = ipa_string.replace('ˈ', '').replace('ˌ', '').replace('.', '')
    
    # Common IPA multi-character sequences (in order of longest first)
    multi_char_phonemes = [
        # Affricates
        'tʃ', 'dʒ', 'ts', 'dz',
        # Nasalized vowels
        'ɛ̃', 'ɔ̃', 'ɑ̃', 'õ', 'ũ', 'ĩ',
        'ɐ̃', 'ẽ', 'w̃',
        # Diphthongs
        'aj', 'aw', 'ɔj', 'ɛj', 'oj', 'uj',
        # Long vowels (if using length markers)
        'aː', 'eː', 'iː', 'oː', 'uː',
        # Other combinations
        'kw', 'gw',
    ]
    
    phonemes = []
    i = 0
    while i < len(ipa_string):
        # Try to match multi-character phonemes first
        matched = False
        for multi in multi_char_phonemes:
            if ipa_string[i:i+len(multi)] == multi:
                phonemes.append(multi)
                i += len(multi)
                matched = True
                break
        
        if not matched:
            # Single character phoneme
            if ipa_string[i] not in ['', ' ']:
                phonemes.append(ipa_string[i])
            i += 1
    
    return phonemes


def load_and_process_data(csv_path: str) -> Dict:
    """
    Load Swadesh list data and process into phoneme sequences.
    
    Returns:
        Dictionary with processed data ready for model training.
    """
    import pandas as pd
    
    df = pd.read_csv(csv_path)
    
    # Languages (excluding Latin which is target)
    source_languages = ['spanish', 'italian', 'french', 'portuguese']
    target_language = 'latin'
    
    data = {
        'concepts': df['concept'].tolist(),
        'source_languages': source_languages,
        'target_language': target_language,
        'source_phonemes': [],  # List of dicts: {lang: phoneme_list}
        'target_phonemes': []    # List of phoneme_lists
    }
    
    # Process each row
    for _, row in df.iterrows():
        source_dict = {}
        for lang in source_languages:
            ipa_str = row[lang]
            phonemes = tokenize_ipa(ipa_str)
            source_dict[lang] = phonemes
        
        target_phonemes = tokenize_ipa(row[target_language])
        
        data['source_phonemes'].append(source_dict)
        data['target_phonemes'].append(target_phonemes)
    
    return data


def print_data_statistics(data: Dict, vocab: PhonemeVocab):
    """Print statistics about the dataset."""
    print("\n" + "="*60)
    print("DATASET STATISTICS")
    print("="*60)
    
    print(f"\nNumber of cognate sets: {len(data['concepts'])}")
    print(f"Source languages: {', '.join(data['source_languages'])}")
    print(f"Target language: {data['target_language']}")
    print(f"Vocabulary size: {vocab.vocab_size}")
    
    # Length statistics
    source_lengths = []
    target_lengths = []
    
    for source_dict, target_seq in zip(data['source_phonemes'], data['target_phonemes']):
        for lang, phonemes in source_dict.items():
            source_lengths.append(len(phonemes))
        target_lengths.append(len(target_seq))
    
    print(f"\nSource sequence lengths:")
    print(f"  Mean: {sum(source_lengths)/len(source_lengths):.2f}")
    print(f"  Min: {min(source_lengths)}, Max: {max(source_lengths)}")
    
    print(f"\nTarget sequence lengths:")
    print(f"  Mean: {sum(target_lengths)/len(target_lengths):.2f}")
    print(f"  Min: {min(target_lengths)}, Max: {max(target_lengths)}")
    
    print("\nExample cognate set:")
    idx = 0
    print(f"  Concept: {data['concepts'][idx]}")
    for lang in data['source_languages']:
        phonemes = data['source_phonemes'][idx][lang]
        print(f"  {lang:12s}: {' '.join(phonemes)}")
    print(f"  {data['target_language']:12s}: {' '.join(data['target_phonemes'][idx])}")
    print("="*60 + "\n")


if __name__ == "__main__":
    # Test the utilities
    data = load_and_process_data('../data/swadesh_ipa.csv')
    
    # Build vocabulary from all phonemes
    all_phonemes = []
    for source_dict in data['source_phonemes']:
        for phonemes in source_dict.values():
            all_phonemes.append(phonemes)
    all_phonemes.extend(data['target_phonemes'])
    
    vocab = PhonemeVocab()
    vocab.build_vocab(all_phonemes)
    
    print_data_statistics(data, vocab)
    
    # Test encoding/decoding
    test_seq = ['a', 'k', 'w', 'a']
    encoded = vocab.encode(test_seq)
    decoded = vocab.decode(encoded)
    print(f"\nTest encoding/decoding:")
    print(f"  Original: {test_seq}")
    print(f"  Encoded:  {encoded}")
    print(f"  Decoded:  {decoded}")
