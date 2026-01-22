#!/usr/bin/env python3
"""
Test UNSUPERVISED GNN Latin Reconstruction Performance

This script evaluates an UNSUPERVISED trained GNN model's ability to 
reconstruct Latin from Romance language cognates.

Usage:
    python test_unsupervised_reconstruction.py --model model.pt --data test_data.csv
"""

import argparse
import json
import csv
import sys
from pathlib import Path
from collections import defaultdict, Counter

import torch
import numpy as np

# Import from unsupervised training script
from train_gnn_4 import (
    FlexiblePhylogeneticTree,
    CognateDataset,
    UnsupervisedPhoneticGNN,
    features_to_ipa,
    ipa_to_english_pronunciation
)

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


# ============================================================================
# Evaluation Metrics (same as supervised version)
# ============================================================================

def levenshtein_distance(s1, s2):
    """Compute Levenshtein edit distance between two strings."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    
    if len(s2) == 0:
        return len(s1)
    
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    
    return previous_row[-1]


def normalized_edit_distance(s1, s2):
    """Normalized Levenshtein distance (0 = identical, 1 = completely different)."""
    dist = levenshtein_distance(s1, s2)
    max_len = max(len(s1), len(s2))
    return dist / max_len if max_len > 0 else 0.0


def character_accuracy(predicted, target):
    """Character-level accuracy (exact match at each position)."""
    if len(predicted) == 0 and len(target) == 0:
        return 1.0
    if len(predicted) == 0 or len(target) == 0:
        return 0.0
    
    matches = sum(1 for p, t in zip(predicted, target) if p == t)
    return matches / max(len(predicted), len(target))


def phoneme_accuracy(predicted, target):
    """Phoneme-level accuracy (treating each IPA symbol as a phoneme)."""
    pred_phonemes = list(predicted)
    target_phonemes = list(target)
    
    if len(pred_phonemes) == 0 and len(target_phonemes) == 0:
        return 1.0
    if len(pred_phonemes) == 0 or len(target_phonemes) == 0:
        return 0.0
    
    matches = sum(1 for p, t in zip(pred_phonemes, target_phonemes) if p == t)
    return matches / max(len(pred_phonemes), len(target_phonemes))


def feature_mse(predicted_features, target_features):
    """Mean squared error on phonetic features."""
    pred = np.array(predicted_features)
    targ = np.array(target_features)
    
    min_len = min(len(pred), len(targ))
    if min_len == 0:
        return float('inf')
    
    pred = pred[:min_len]
    targ = targ[:min_len]
    
    return np.mean((pred - targ) ** 2)


def lcs_similarity(s1, s2):
    """LCS-based similarity score (0-1)."""
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i-1] == s2[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    
    lcs_len = dp[m][n]
    max_len = max(len(s1), len(s2))
    return lcs_len / max_len if max_len > 0 else 0.0


# ============================================================================
# Comprehensive Testing for Unsupervised Model
# ============================================================================

class UnsupervisedReconstructionTester:
    """Testing framework for UNSUPERVISED Latin reconstruction."""
    
    def __init__(self, model, dataset, device, tree):
        self.model = model
        self.dataset = dataset
        self.device = device
        self.tree = tree
        self.edge_index = tree.get_edge_index().to(device)
        
        self.results = []
        self.metrics = defaultdict(list)
        self.confusion_pairs = Counter()
        
    def test_all(self):
        """Run complete test suite."""
        print("\n" + "="*70)
        print("TESTING UNSUPERVISED LATIN RECONSTRUCTION")
        print("="*70)
        print("Note: This model NEVER saw Latin during training!")
        print("="*70)
        
        self.model.eval()
        
        iterator = tqdm(range(len(self.dataset)), desc="Testing") if HAS_TQDM else range(len(self.dataset))
        
        for idx in iterator:
            result = self._test_single_example(idx)
            self.results.append(result)
            self._update_metrics(result)
        
        return self._compute_summary()
    
    def _test_single_example(self, idx):
        """Test a single cognate set."""
        features, lengths, latin_target, latin_length = self.dataset[idx]
        
        # Add batch dimension
        features_batch = features.unsqueeze(0).to(self.device)
        lengths_batch = lengths.unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            # Get latent Latin reconstruction (second return value)
            _, latent_latin = self.model(features_batch, lengths_batch, self.edge_index)
        
        # Get actual sequences
        latin_len = latin_length.item()
        predicted_seq = latent_latin[0, :latin_len, :].cpu().numpy()
        target_seq = latin_target[:latin_len, :].numpy()
        
        # Get full sequence for better reconstruction
        max_pred_len = min(50, latent_latin.shape[1])
        predicted_full = latent_latin[0, :max_pred_len, :].cpu().numpy()
        
        # Convert to IPA
        predicted_ipa = features_to_ipa(predicted_full)
        target_ipa = features_to_ipa(target_seq)
        
        # Truncate prediction to reasonable length
        if len(predicted_ipa) > len(target_ipa) * 1.5:
            predicted_ipa = predicted_ipa[:int(len(target_ipa) * 1.5)]
        
        # Convert to pronunciation
        predicted_eng = ipa_to_english_pronunciation(predicted_ipa)
        target_eng = ipa_to_english_pronunciation(target_ipa)
        
        # Get cognate info
        cognate_set = self.dataset.cognate_sets[idx]
        
        # Get Romance inputs
        lang_to_node = self.tree.get_language_to_node_id()
        romance_forms = {}
        for lang in self.tree.leaf_languages:
            node_id = lang_to_node[lang]
            lang_len = lengths[node_id].item()
            if lang_len > 0:
                lang_features = features[node_id, :lang_len, :].numpy()
                lang_ipa = features_to_ipa(lang_features)
                lang_eng = ipa_to_english_pronunciation(lang_ipa)
                romance_forms[lang] = {
                    'ipa': lang_ipa,
                    'pronunciation': lang_eng
                }
        
        # Compute metrics
        result = {
            'concept': cognate_set['concept'],
            'english': cognate_set['english'],
            'romance_forms': romance_forms,
            'predicted': {
                'ipa': predicted_ipa,
                'pronunciation': predicted_eng,
                'features': predicted_seq.tolist()
            },
            'target': {
                'ipa': target_ipa,
                'pronunciation': target_eng,
                'features': target_seq.tolist()
            },
            'metrics': {
                'ipa_char_accuracy': character_accuracy(predicted_ipa, target_ipa),
                'pronunciation_char_accuracy': character_accuracy(predicted_eng, target_eng),
                'ipa_edit_distance': normalized_edit_distance(predicted_ipa, target_ipa),
                'pronunciation_edit_distance': normalized_edit_distance(predicted_eng, target_eng),
                'ipa_lcs_similarity': lcs_similarity(predicted_ipa, target_ipa),
                'pronunciation_lcs_similarity': lcs_similarity(predicted_eng, target_eng),
                'phoneme_accuracy': phoneme_accuracy(predicted_ipa, target_ipa),
                'feature_mse': feature_mse(predicted_seq, target_seq),
                'length_ratio': len(predicted_ipa) / len(target_ipa) if len(target_ipa) > 0 else 0,
            }
        }
        
        # Track confusions
        for p, t in zip(predicted_ipa, target_ipa):
            if p != t:
                self.confusion_pairs[(t, p)] += 1
        
        return result
    
    def _update_metrics(self, result):
        """Update running metrics."""
        for metric_name, value in result['metrics'].items():
            self.metrics[metric_name].append(value)
    
    def _compute_summary(self):
        """Compute summary statistics."""
        summary = {
            'total_examples': len(self.results),
            'overall_metrics': {},
            'top_confusions': [],
            'perfect_reconstructions': 0,
            'near_perfect_reconstructions': 0,
        }
        
        # Compute means and std devs
        for metric_name, values in self.metrics.items():
            summary['overall_metrics'][metric_name] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'median': float(np.median(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values))
            }
        
        # Count perfect and near-perfect
        for result in self.results:
            ipa_acc = result['metrics']['ipa_char_accuracy']
            if ipa_acc == 1.0:
                summary['perfect_reconstructions'] += 1
            if ipa_acc >= 0.9:
                summary['near_perfect_reconstructions'] += 1
        
        # Top confusions
        summary['top_confusions'] = [
            {'target': t, 'predicted': p, 'count': c}
            for (t, p), c in self.confusion_pairs.most_common(20)
        ]
        
        return summary
    
    def print_summary(self, summary):
        """Print summary statistics in readable format."""
        print("\n" + "="*70)
        print("UNSUPERVISED RECONSTRUCTION - PERFORMANCE SUMMARY")
        print("="*70)
        
        print(f"\nTotal examples tested: {summary['total_examples']}")
        print(f"Perfect reconstructions: {summary['perfect_reconstructions']} ({summary['perfect_reconstructions']/summary['total_examples']*100:.1f}%)")
        print(f"Near-perfect (≥90% IPA accuracy): {summary['near_perfect_reconstructions']} ({summary['near_perfect_reconstructions']/summary['total_examples']*100:.1f}%)")
        
        print("\n" + "-"*70)
        print("METRIC AVERAGES")
        print("-"*70)
        
        metrics = summary['overall_metrics']
        
        print(f"\nIPA Metrics:")
        print(f"  Character Accuracy:     {metrics['ipa_char_accuracy']['mean']*100:6.2f}% (±{metrics['ipa_char_accuracy']['std']*100:.2f}%)")
        print(f"  Edit Distance (norm):   {metrics['ipa_edit_distance']['mean']:6.3f} (±{metrics['ipa_edit_distance']['std']:.3f})")
        print(f"  LCS Similarity:         {metrics['ipa_lcs_similarity']['mean']*100:6.2f}% (±{metrics['ipa_lcs_similarity']['std']*100:.2f}%)")
        print(f"  Phoneme Accuracy:       {metrics['phoneme_accuracy']['mean']*100:6.2f}% (±{metrics['phoneme_accuracy']['std']*100:.2f}%)")
        
        print(f"\nPronunciation Metrics:")
        print(f"  Character Accuracy:     {metrics['pronunciation_char_accuracy']['mean']*100:6.2f}% (±{metrics['pronunciation_char_accuracy']['std']*100:.2f}%)")
        print(f"  Edit Distance (norm):   {metrics['pronunciation_edit_distance']['mean']:6.3f} (±{metrics['pronunciation_edit_distance']['std']:.3f})")
        print(f"  LCS Similarity:         {metrics['pronunciation_lcs_similarity']['mean']*100:6.2f}% (±{metrics['pronunciation_lcs_similarity']['std']*100:.2f}%)")
        
        print(f"\nOther Metrics:")
        print(f"  Feature MSE:            {metrics['feature_mse']['mean']:6.4f} (±{metrics['feature_mse']['std']:.4f})")
        print(f"  Length Ratio:           {metrics['length_ratio']['mean']:6.3f} (±{metrics['length_ratio']['std']:.3f})")
        
        print("\n" + "-"*70)
        print("TOP 10 PHONEME CONFUSIONS")
        print("-"*70)
        print(f"{'Target':^10s} {'Predicted':^10s} {'Count':^10s}")
        print("-"*70)
        for conf in summary['top_confusions'][:10]:
            target_display = conf['target'] if conf['target'] else '(none)'
            pred_display = conf['predicted'] if conf['predicted'] else '(none)'
            print(f"{target_display:^10s} {pred_display:^10s} {conf['count']:^10d}")
    
    def show_examples(self, num_best=5, num_worst=5):
        """Show best and worst reconstruction examples."""
        
        sorted_results = sorted(self.results, 
                               key=lambda x: x['metrics']['ipa_char_accuracy'],
                               reverse=True)
        
        print("\n" + "="*70)
        print(f"TOP {num_best} BEST RECONSTRUCTIONS")
        print("="*70)
        
        for result in sorted_results[:num_best]:
            self._print_example(result)
        
        print("\n" + "="*70)
        print(f"TOP {num_worst} WORST RECONSTRUCTIONS")
        print("="*70)
        
        for result in sorted_results[-num_worst:]:
            self._print_example(result)
    
    def _print_example(self, result):
        """Print a single reconstruction example."""
        print(f"\nConcept: {result['english']}")
        if result['english'] != result['concept']:
            print(f"         (ID: {result['concept']})")
        print("-" * 70)
        
        # Romance inputs
        for lang, forms in sorted(result['romance_forms'].items()):
            print(f"  {lang:12s}: {forms['pronunciation']:30s} [{forms['ipa']}]")
        
        # Predicted
        print(f"\n  PREDICTED (unsupervised):")
        print(f"    {result['predicted']['pronunciation']:30s} [{result['predicted']['ipa']}]")
        
        # Target
        print(f"\n  GROUND TRUTH:")
        print(f"    {result['target']['pronunciation']:30s} [{result['target']['ipa']}]")
        
        # Metrics
        m = result['metrics']
        print(f"\n  Metrics:")
        print(f"    IPA Char Accuracy:    {m['ipa_char_accuracy']*100:5.1f}%")
        print(f"    Pronunciation Acc:    {m['pronunciation_char_accuracy']*100:5.1f}%")
        print(f"    Edit Distance:        {m['ipa_edit_distance']:.3f}")
        print(f"    Feature MSE:          {m['feature_mse']:.4f}")
    
    def export_results(self, output_path):
        """Export detailed results to JSON."""
        output_data = {
            'results': self.results,
            'summary': self._compute_summary(),
            'model_type': 'unsupervised'
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"\nDetailed results exported to: {output_path}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Test UNSUPERVISED GNN Latin reconstruction performance',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--model', required=True, help='Path to trained model checkpoint')
    parser.add_argument('--data', required=True, help='Test data CSV file')
    parser.add_argument('--output', help='Path to save detailed results JSON')
    parser.add_argument('--num-best', type=int, default=5, help='Number of best examples to show')
    parser.add_argument('--num-worst', type=int, default=5, help='Number of worst examples to show')
    parser.add_argument('--max-length', type=int, default=50, help='Maximum sequence length')
    parser.add_argument('--hidden-dim', type=int, default=128, help='Hidden dimension (must match training)')
    parser.add_argument('--num-layers', type=int, default=3, help='Number of GNN layers (must match training)')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load checkpoint
    print(f"\nLoading model from {args.model}...")
    checkpoint = torch.load(args.model, map_location=device, weights_only=False)
    
    # Get languages from checkpoint
    languages = checkpoint.get('languages')
    if languages is None:
        print("ERROR: Model checkpoint doesn't contain language information")
        print("Attempting to detect from data file...")
        
        csv.field_size_limit(sys.maxsize)
        
        with open(args.data, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            languages = [field for field in fieldnames if field not in ['concept', 'latin', 'english']]
    
    print(f"Languages: {', '.join(languages)}")
    
    # Build phylogenetic tree
    print("\nBuilding phylogenetic tree...")
    tree = FlexiblePhylogeneticTree(languages)
    
    # Load test data
    print(f"\nLoading test data from {args.data}...")
    dataset = CognateDataset(args.data, tree, max_length=args.max_length)
    print(f"Loaded {len(dataset)} test examples")
    
    # Create model
    print("\nInitializing UNSUPERVISED model...")
    model = UnsupervisedPhoneticGNN(
        feature_dim=24,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        tree=tree
    ).to(device)
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded model from epoch {checkpoint.get('epoch', 'unknown')}")
    print(f"Reconstruction loss: {checkpoint.get('recon_loss', 'unknown')}")
    print(f"Latin validation loss: {checkpoint.get('latin_loss', 'unknown')}")
    
    # Run tests
    tester = UnsupervisedReconstructionTester(model, dataset, device, tree)
    summary = tester.test_all()
    
    # Print results
    tester.print_summary(summary)
    tester.show_examples(num_best=args.num_best, num_worst=args.num_worst)
    
    # Export if requested
    if args.output:
        tester.export_results(args.output)
    
    print("\n" + "="*70)
    print("TESTING COMPLETE")
    print("="*70)
    print("\nReminder: This model learned Latin as a LATENT VARIABLE")
    print("          Latin ground truth was NEVER used during training!")


if __name__ == "__main__":
    main()
