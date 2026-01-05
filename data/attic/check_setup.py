"""
Setup verification script - checks if everything is installed and working correctly.
"""

import sys
import os

def check_python_version():
    """Check Python version."""
    print("="*70)
    print("CHECKING PYTHON VERSION")
    print("="*70)
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    if version.major >= 3 and version.minor >= 8:
        print("✓ Python version is compatible (3.8+)")
        return True
    else:
        print("✗ Python version too old. Need 3.8+")
        return False

def check_dependencies():
    """Check if required packages are installed."""
    print("\n" + "="*70)
    print("CHECKING DEPENDENCIES")
    print("="*70)
    
    required = {
        'torch': 'PyTorch',
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'matplotlib': 'Matplotlib',
        'sklearn': 'Scikit-learn',
        'tqdm': 'tqdm'
    }
    
    missing = []
    installed = []
    
    for module, name in required.items():
        try:
            __import__(module)
            print(f"✓ {name:20s} - installed")
            installed.append(name)
        except ImportError:
            print(f"✗ {name:20s} - NOT installed")
            missing.append(module)
    
    return missing

def check_file_structure():
    """Check if all required files and directories exist."""
    print("\n" + "="*70)
    print("CHECKING FILE STRUCTURE")
    print("="*70)
    
    required_files = [
        'main.py',
        'demo.py',
        'requirements.txt',
        'README.md',
        'data/swadesh_ipa.csv',
        'models/__init__.py',
        'models/seq2seq_model.py',
        'models/trainer.py',
        'utils/__init__.py',
        'utils/phoneme_utils.py',
        'utils/dataset.py'
    ]
    
    all_present = True
    for filepath in required_files:
        if os.path.exists(filepath):
            print(f"✓ {filepath}")
        else:
            print(f"✗ {filepath} - MISSING")
            all_present = False
    
    return all_present

def check_data():
    """Check if data file can be loaded."""
    print("\n" + "="*70)
    print("CHECKING DATA FILE")
    print("="*70)
    
    try:
        import pandas as pd
        df = pd.read_csv('data/swadesh_ipa.csv')
        print(f"✓ Data file loaded successfully")
        print(f"  - {len(df)} rows")
        print(f"  - Columns: {', '.join(df.columns.tolist())}")
        return True
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return False

def test_imports():
    """Test if our custom modules can be imported."""
    print("\n" + "="*70)
    print("TESTING MODULE IMPORTS")
    print("="*70)
    
    tests = [
        ('utils.phoneme_utils', 'Phoneme utilities'),
        ('utils.dataset', 'Dataset module'),
        ('models.seq2seq_model', 'Model architecture'),
        ('models.trainer', 'Trainer module')
    ]
    
    all_pass = True
    for module_name, description in tests:
        try:
            __import__(module_name)
            print(f"✓ {description:30s} - imports successfully")
        except Exception as e:
            print(f"✗ {description:30s} - ERROR: {e}")
            all_pass = False
    
    return all_pass

def run_quick_test():
    """Run a quick functionality test."""
    print("\n" + "="*70)
    print("RUNNING QUICK FUNCTIONALITY TEST")
    print("="*70)
    
    try:
        from utils.phoneme_utils import tokenize_ipa, load_and_process_data, PhonemeVocab
        
        # Test tokenization
        test_word = "ˈa.ɣwa"
        phonemes = tokenize_ipa(test_word)
        print(f"✓ Tokenization works: '{test_word}' → {phonemes}")
        
        # Test data loading
        data = load_and_process_data('data/swadesh_ipa.csv')
        print(f"✓ Data loading works: {len(data['concepts'])} cognate sets loaded")
        
        # Test vocabulary building
        all_phonemes = []
        for source_dict in data['source_phonemes']:
            for phonemes in source_dict.values():
                all_phonemes.append(phonemes)
        
        vocab = PhonemeVocab()
        vocab.build_vocab(all_phonemes)
        print(f"✓ Vocabulary building works: {vocab.vocab_size} phonemes")
        
        return True
        
    except Exception as e:
        print(f"✗ Functionality test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all checks."""
    print("\n" + "="*70)
    print("LATIN RECONSTRUCTION PROJECT - SETUP VERIFICATION")
    print("="*70)
    print("\nThis script checks if everything is set up correctly.\n")
    
    results = {}
    
    # Run all checks
    results['python'] = check_python_version()
    results['files'] = check_file_structure()
    
    missing_deps = check_dependencies()
    results['dependencies'] = len(missing_deps) == 0
    
    if results['dependencies']:
        results['data'] = check_data()
        results['imports'] = test_imports()
        results['test'] = run_quick_test()
    else:
        print("\n⚠ Skipping advanced checks until dependencies are installed")
        results['data'] = False
        results['imports'] = False
        results['test'] = False
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    all_good = all(results.values())
    
    if all_good:
        print("\n🎉 ALL CHECKS PASSED! 🎉")
        print("\nYou're ready to run the project!")
        print("\nNext steps:")
        print("  1. Run demo:    python demo.py")
        print("  2. Run training: python main.py")
        
    else:
        print("\n⚠ SOME CHECKS FAILED")
        print("\nIssues found:")
        
        if not results['python']:
            print("  • Python version too old - upgrade to 3.8+")
        
        if not results['files']:
            print("  • Some files are missing - make sure all files were downloaded")
        
        if not results['dependencies']:
            print("  • Missing dependencies - install them:")
            print(f"\n    pip install {' '.join(missing_deps)}")
            print("\n    Or install all at once:")
            print("    pip install -r requirements.txt")
        
        if results['dependencies'] and not results['imports']:
            print("  • Module import issues - check file locations")
        
        if results['dependencies'] and not results['test']:
            print("  • Functionality test failed - see error above")
    
    print("\n" + "="*70)
    
    return 0 if all_good else 1

if __name__ == "__main__":
    sys.exit(main())
