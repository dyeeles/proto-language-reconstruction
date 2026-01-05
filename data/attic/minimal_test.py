"""
Minimal test - verifies basic functionality without full dependencies.
Run this if you're having issues with the full setup checker.
"""

print("="*70)
print("MINIMAL FUNCTIONALITY TEST")
print("="*70)

# Test 1: Python version
print("\n1. Python version check...")
import sys
print(f"   Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
if sys.version_info >= (3, 8):
    print("   ✓ Version OK")
else:
    print("   ✗ Version too old (need 3.8+)")

# Test 2: File existence
print("\n2. File structure check...")
import os
required = ['main.py', 'demo.py', 'data/swadesh_ipa.csv', 
            'utils/phoneme_utils.py', 'models/seq2seq_model.py']
all_present = True
for f in required:
    exists = os.path.exists(f)
    status = "✓" if exists else "✗"
    print(f"   {status} {f}")
    if not exists:
        all_present = False

if not all_present:
    print("\n   ⚠ Some files missing. Make sure you're in the project directory:")
    print("   cd path/to/latin_reconstruction")
    print("   python minimal_test.py")

# Test 3: CSV reading (minimal dependencies)
print("\n3. Data file check...")
try:
    with open('data/swadesh_ipa.csv', 'r') as f:
        lines = f.readlines()
    print(f"   ✓ CSV file readable ({len(lines)} lines)")
except Exception as e:
    print(f"   ✗ Error: {e}")

# Test 4: Import our modules
print("\n4. Module import check...")
try:
    sys.path.insert(0, os.getcwd())
    from utils import phoneme_utils
    print("   ✓ phoneme_utils imports")
except Exception as e:
    print(f"   ✗ phoneme_utils error: {e}")
    print("   Make sure utils/__init__.py exists")

try:
    from models import seq2seq_model
    print("   ✓ seq2seq_model imports")
except Exception as e:
    print(f"   ✗ seq2seq_model error: {e}")
    print("   (This may fail without PyTorch - OK for demo)")

# Test 5: Basic tokenization
print("\n5. Tokenization test...")
try:
    from utils.phoneme_utils import tokenize_ipa
    test_cases = [
        ("ˈa.ɣwa", ['a', 'ɣ', 'w', 'a']),
        ("pɛʁ", ['p', 'ɛ', 'ʁ']),
    ]
    
    all_pass = True
    for ipa, expected in test_cases:
        result = tokenize_ipa(ipa)
        if result == expected:
            print(f"   ✓ '{ipa}' → {result}")
        else:
            print(f"   ✗ '{ipa}' → {result} (expected {expected})")
            all_pass = False
    
    if all_pass:
        print("   ✓ Tokenization working correctly")
        
except Exception as e:
    print(f"   ✗ Error: {e}")

print("\n" + "="*70)
print("SUMMARY")
print("="*70)

print("\nIf all tests passed (except maybe PyTorch import):")
print("  → Run: python demo.py")
print("  → This works without PyTorch!")

print("\nTo train the model:")
print("  → Install: pip install torch numpy pandas matplotlib scikit-learn tqdm")
print("  → Run: python main.py")

print("\nFor full diagnostics:")
print("  → Run: python check_setup.py")

print("="*70)
