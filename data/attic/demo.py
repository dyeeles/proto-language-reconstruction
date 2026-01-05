"""
Demo script to showcase the Latin reconstruction project structure and data processing.
This script demonstrates the data pipeline without requiring model training.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.phoneme_utils import load_and_process_data, PhonemeVocab, tokenize_ipa


def demo_tokenization():
    """Demonstrate IPA tokenization."""
    print("\n" + "="*70)
    print("IPA TOKENIZATION DEMO")
    print("="*70)
    
    examples = [
        ("Spanish 'agua'", "ˈa.ɣwa"),
        ("Italian 'acqua'", "ˈak.kwa"),
        ("French 'eau'", "o"),
        ("Portuguese 'água'", "ˈa.ɡwɐ"),
        ("Latin 'aqua'", "ˈak.wa"),
    ]
    
    print("\nShowing how IPA strings are broken into individual phonemes:")
    print("-" * 70)
    
    for label, ipa_string in examples:
        phonemes = tokenize_ipa(ipa_string)
        print(f"\n{label:20s}: {ipa_string}")
        print(f"{'Tokenized':20s}: [{', '.join(phonemes)}]")
        print(f"{'# phonemes':20s}: {len(phonemes)}")


def demo_data_loading():
    """Demonstrate data loading and vocabulary building."""
    print("\n" + "="*70)
    print("DATA LOADING DEMO")
    print("="*70)
    
    # Load data
    print("\nLoading Swadesh list data...")
    data = load_and_process_data('data/swadesh_ipa.csv')
    
    print(f"\nDataset contains {len(data['concepts'])} cognate sets")
    print(f"Source languages: {', '.join(data['source_languages'])}")
    print(f"Target language: {data['target_language']}")
    
    # Build vocabulary
    print("\nBuilding phoneme vocabulary...")
    all_phonemes = []
    for source_dict in data['source_phonemes']:
        for phonemes in source_dict.values():
            all_phonemes.append(phonemes)
    all_phonemes.extend(data['target_phonemes'])
    
    vocab = PhonemeVocab()
    vocab.build_vocab(all_phonemes)
    
    # Show vocabulary
    print(f"\nTotal vocabulary size: {vocab.vocab_size} phonemes")
    print(f"Special tokens: {list(vocab.special_tokens.keys())}")
    
    # Get unique phonemes (excluding special tokens)
    unique_phonemes = [p for p in vocab.phoneme2idx.keys() 
                      if p not in vocab.special_tokens.keys()]
    print(f"\nUnique phonemes in dataset ({len(unique_phonemes)}):")
    print("  " + ", ".join(sorted(unique_phonemes)[:30]) + "...")
    
    return data, vocab


def demo_cognate_sets(data, vocab, num_examples=5):
    """Show example cognate sets."""
    print("\n" + "="*70)
    print("COGNATE SET EXAMPLES")
    print("="*70)
    
    print(f"\nShowing {num_examples} example cognate sets:")
    print("(How the same Latin word evolved into different Romance languages)")
    
    for i in range(min(num_examples, len(data['concepts']))):
        print(f"\n{'-'*70}")
        print(f"Cognate Set #{i+1}: '{data['concepts'][i].upper()}'")
        print(f"{'-'*70}")
        
        # Show each language
        max_lang_len = max(len(lang) for lang in data['source_languages'])
        max_lang_len = max(max_lang_len, len(data['target_language']))
        
        for lang in data['source_languages']:
            phonemes = data['source_phonemes'][i][lang]
            phoneme_str = " ".join(phonemes)
            encoded = vocab.encode(phonemes)
            print(f"  {lang.capitalize():12s}: {phoneme_str:25s} → {encoded[:8]}...")
        
        # Show target (Latin)
        target_phonemes = data['target_phonemes'][i]
        target_str = " ".join(target_phonemes)
        target_encoded = vocab.encode(target_phonemes)
        print(f"  {data['target_language'].capitalize():12s}: {target_str:25s} → {target_encoded[:8]}...")
        print(f"  {'':12s}  {'↑ THIS IS WHAT THE MODEL TRIES TO RECONSTRUCT ↑':^50}")


def demo_model_architecture():
    """Explain the model architecture conceptually."""
    print("\n" + "="*70)
    print("MODEL ARCHITECTURE")
    print("="*70)
    
    architecture = """
The model uses a multi-encoder attention-based architecture:

1. ENCODERS (one per Romance language):
   ┌─────────────────────────────────────────────────┐
   │ Spanish:    [a, ɣ, w, a] → LSTM → Hidden State  │
   │ Italian:    [a, k, w, a] → LSTM → Hidden State  │
   │ French:     [o]          → LSTM → Hidden State  │
   │ Portuguese: [a, ɡ, w, ɐ] → LSTM → Hidden State  │
   └─────────────────────────────────────────────────┘
                           ↓
2. ATTENTION MECHANISM:
   - Decoder looks at ALL encoder outputs
   - Learns which language to trust for each Latin phoneme
   - Example: When reconstructing /k/, might focus on Italian/Spanish
              and ignore French (which often has /s/ due to palatalization)
                           ↓
3. DECODER:
   - Generates Latin word one phoneme at a time
   - Uses attention context to decide each phoneme
   - Output: [a, k, w, a] ← Reconstructed Latin!

The model learns patterns like:
  • Spanish /d/ often comes from Latin /t/ (voicing)
  • French often loses final consonants
  • Italian preserves Latin consonants well
  • Portuguese nasalizes vowels
"""
    print(architecture)


def demo_training_process():
    """Explain the training process."""
    print("\n" + "="*70)
    print("TRAINING PROCESS")
    print("="*70)
    
    process = """
Training happens in these steps:

1. DATA SPLIT:
   - 70% Training (28 cognate sets)
   - 15% Validation (6 cognate sets)
   - 15% Test (6 cognate sets)

2. TRAINING LOOP (each epoch):
   
   For each batch:
   a) Feed Romance words through encoders
   b) Decoder tries to generate Latin word
   c) Compare prediction to actual Latin
   d) Calculate loss (how wrong was it?)
   e) Update model weights to improve
   
   Teacher Forcing Schedule:
   - Early epochs: Show correct Latin phoneme 90% of the time
   - Later epochs: Model uses its own predictions (10% teacher forcing)
   - Helps model learn gradually

3. VALIDATION:
   - After each epoch, test on validation set
   - Track accuracy
   - Save best model

4. EVALUATION METRICS:
   - Phoneme Accuracy: % of individual phonemes correct
   - Sequence Accuracy: % of complete words correct
   - Edit Distance: How many changes needed to fix prediction
   - Position Analysis: Which positions (start/middle/end) work best

Expected Performance:
   - Phoneme accuracy: 60-75%
   - Sequence accuracy: 20-40%
   - Better on initial consonants than final ones
"""
    print(process)


def demo_example_learning():
    """Show what the model learns through examples."""
    print("\n" + "="*70)
    print("WHAT THE MODEL LEARNS")
    print("="*70)
    
    print("\nThe model discovers sound change patterns automatically:")
    
    examples = [
        {
            'concept': 'father',
            'spanish': 'padre [p a d ɾ e]',
            'italian': 'padre [p a d r e]',
            'french': 'père [p ɛ ʁ]',
            'portuguese': 'pai [p a j]',
            'latin': 'pater [p a t e r]',
            'pattern': 'Spanish /d/ ← Latin /t/ (intervocalic voicing)'
        },
        {
            'concept': 'water',
            'spanish': 'agua [a ɣ w a]',
            'italian': 'acqua [a k w a]',
            'french': 'eau [o]',
            'portuguese': 'água [a ɡ w ɐ]',
            'latin': 'aqua [a k w a]',
            'pattern': 'French often reduces/loses sounds; Italian preserves Latin'
        },
        {
            'concept': 'fire',
            'spanish': 'fuego [f w e ɣ o]',
            'italian': 'fuoco [f w ɔ k o]',
            'french': 'feu [f ø]',
            'portuguese': 'fogo [f o ɡ u]',
            'latin': 'focus [f ɔ k u s]',
            'pattern': 'Final /s/ lost in Romance; /k/ → /ɡ/ in Spanish'
        }
    ]
    
    for i, ex in enumerate(examples, 1):
        print(f"\n{'-'*70}")
        print(f"Example {i}: {ex['concept'].upper()}")
        print(f"{'-'*70}")
        print(f"  Spanish:    {ex['spanish']}")
        print(f"  Italian:    {ex['italian']}")
        print(f"  French:     {ex['french']}")
        print(f"  Portuguese: {ex['portuguese']}")
        print(f"  → Latin:    {ex['latin']}")
        print(f"\n  Pattern learned: {ex['pattern']}")


def main():
    """Run all demonstrations."""
    print("\n" + "="*70)
    print("LATIN RECONSTRUCTION PROJECT - DEMONSTRATION")
    print("="*70)
    print("\nThis demo shows how the project works without running the full training.")
    print("(Training requires PyTorch and takes ~10-30 minutes)")
    
    # Demo 1: Tokenization
    demo_tokenization()
    
    # Demo 2: Data loading
    data, vocab = demo_data_loading()
    
    # Demo 3: Cognate sets
    demo_cognate_sets(data, vocab, num_examples=5)
    
    # Demo 4: Architecture
    demo_model_architecture()
    
    # Demo 5: Training process
    demo_training_process()
    
    # Demo 6: Learning examples
    demo_example_learning()
    
    # Final summary
    print("\n" + "="*70)
    print("NEXT STEPS")
    print("="*70)
    print("\nTo actually train the model:")
    print("  1. Install PyTorch: pip install torch")
    print("  2. Run training: python main.py")
    print("  3. Wait ~10-30 minutes for training to complete")
    print("  4. Check results/ directory for visualizations and metrics")
    
    print("\nProject files created:")
    print("  • main.py              - Main training script")
    print("  • models/              - Model architecture and training code")
    print("  • utils/               - Data processing utilities")
    print("  • data/                - Swadesh list with IPA transcriptions")
    print("  • README.md            - Full documentation")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
