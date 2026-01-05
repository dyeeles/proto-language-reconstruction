"""
Configurable Latin Reconstruction Training Script

Usage:
  python train_configurable.py --epochs 50 --batch-size 8 --hidden 128
  python train_configurable.py --help  # See all options

This script lets you experiment with different hyperparameters to find what works best.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import argparse
from utils.phoneme_utils import load_and_process_data, PhonemeVocab, print_data_statistics
from utils.dataset import create_dataloaders
from models.seq2seq_model import LatinReconstructionModel
from models.trainer import Trainer, evaluate_model, print_evaluation_results


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def create_teacher_forcing_schedule(initial, final, decay_epochs):
    """Factory function to create teacher forcing schedules."""
    def schedule(epoch):
        if epoch >= decay_epochs:
            return final
        progress = epoch / decay_epochs
        return initial - (initial - final) * progress
    return schedule


def parse_args():
    parser = argparse.ArgumentParser(
        description='Train Latin reconstruction model with configurable parameters',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data options
    parser.add_argument('--data', type=str, 
                       default='data/swadesh_100_complete.csv',
                       help='Path to dataset CSV file')
    parser.add_argument('--train-split', type=float, default=0.7,
                       help='Proportion of data for training')
    parser.add_argument('--val-split', type=float, default=0.15,
                       help='Proportion of data for validation')
    
    # Model architecture
    parser.add_argument('--embed-size', type=int, default=64,
                       help='Embedding dimension size')
    parser.add_argument('--hidden-size', type=int, default=128,
                       help='Hidden layer size for LSTM')
    parser.add_argument('--num-layers', type=int, default=1,
                       help='Number of LSTM layers')
    parser.add_argument('--dropout', type=float, default=0.4,
                       help='Dropout rate for regularization')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=8,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.0005,
                       help='Learning rate')
    parser.add_argument('--patience', type=int, default=15,
                       help='Early stopping patience (epochs)')
    
    # Teacher forcing
    parser.add_argument('--tf-initial', type=float, default=1.0,
                       help='Initial teacher forcing ratio')
    parser.add_argument('--tf-final', type=float, default=0.7,
                       help='Final teacher forcing ratio')
    parser.add_argument('--tf-decay', type=int, default=40,
                       help='Epochs over which to decay teacher forcing')
    
    # Other
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    parser.add_argument('--output-name', type=str, default='default',
                       help='Name for output files')
    
    # Presets
    parser.add_argument('--preset', type=str, choices=['tiny', 'small', 'medium', 'large'],
                       help='Use a preset configuration (overrides individual params)')
    
    return parser.parse_args()


def apply_preset(args):
    """Apply preset configurations."""
    if args.preset == 'tiny':
        # Minimal model for very small datasets
        args.embed_size = 32
        args.hidden_size = 64
        args.num_layers = 1
        args.dropout = 0.5
        args.batch_size = 4
        args.epochs = 100
        args.lr = 0.0003
        args.tf_initial = 1.0
        args.tf_final = 0.8
        
    elif args.preset == 'small':
        # Good for 50-100 examples
        args.embed_size = 64
        args.hidden_size = 128
        args.num_layers = 1
        args.dropout = 0.4
        args.batch_size = 8
        args.epochs = 50
        args.lr = 0.0005
        args.tf_initial = 1.0
        args.tf_final = 0.7
        
    elif args.preset == 'medium':
        # Good for 100-200 examples
        args.embed_size = 96
        args.hidden_size = 192
        args.num_layers = 2
        args.dropout = 0.3
        args.batch_size = 16
        args.epochs = 50
        args.lr = 0.001
        args.tf_initial = 0.95
        args.tf_final = 0.6
        
    elif args.preset == 'large':
        # For 200+ examples
        args.embed_size = 128
        args.hidden_size = 256
        args.num_layers = 2
        args.dropout = 0.3
        args.batch_size = 16
        args.epochs = 50
        args.lr = 0.001
        args.tf_initial = 0.9
        args.tf_final = 0.5
    
    return args


def main():
    args = parse_args()
    
    # Apply preset if specified
    if args.preset:
        args = apply_preset(args)
    
    # Print configuration
    print("\n" + "="*70)
    print("LATIN RECONSTRUCTION - CONFIGURABLE TRAINING")
    print("="*70)
    if args.preset:
        print(f"\n📝 Using preset: {args.preset.upper()}")
    print(f"\n📊 Configuration:")
    print(f"   Dataset: {args.data}")
    print(f"   Model: embed={args.embed_size}, hidden={args.hidden_size}, layers={args.num_layers}")
    print(f"   Training: epochs={args.epochs}, batch={args.batch_size}, lr={args.lr}")
    print(f"   Regularization: dropout={args.dropout}, patience={args.patience}")
    print(f"   Teacher forcing: {args.tf_initial} → {args.tf_final} over {args.tf_decay} epochs")
    print("="*70)
    
    # Setup
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Using device: {device}")
    
    # Create output directories
    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # Load data
    print("\n📁 Loading data...")
    data = load_and_process_data(args.data)
    print(f"   Loaded {len(data['concepts'])} cognate sets")
    
    # Build vocabulary
    print("\n🔤 Building vocabulary...")
    all_phonemes = []
    for source_dict in data['source_phonemes']:
        for phonemes in source_dict.values():
            all_phonemes.append(phonemes)
    all_phonemes.extend(data['target_phonemes'])
    
    vocab = PhonemeVocab()
    vocab.build_vocab(all_phonemes)
    vocab.save(f'checkpoints/vocab_{args.output_name}.json')
    
    print_data_statistics(data, vocab)
    
    # Create dataloaders
    print("\n📦 Creating dataloaders...")
    train_loader, val_loader, test_loader = create_dataloaders(
        data, vocab,
        batch_size=args.batch_size,
        train_split=args.train_split,
        val_split=args.val_split,
        seed=args.seed
    )
    
    train_size = len(train_loader.dataset)
    val_size = len(val_loader.dataset)
    test_size = len(test_loader.dataset)
    
    print(f"   Training:   {train_size} examples ({train_size * args.epochs:,} total training steps)")
    print(f"   Validation: {val_size} examples")
    print(f"   Test:       {test_size} examples")
    
    # Check for potential issues
    if train_size < 50:
        print(f"\n⚠️  WARNING: Only {train_size} training examples!")
        print("   Consider using --preset tiny for very small datasets")
    
    # Create model
    print("\n🤖 Creating model...")
    model = LatinReconstructionModel(
        vocab_size=vocab.vocab_size,
        embed_size=args.embed_size,
        hidden_size=args.hidden_size,
        num_sources=len(data['source_languages']),
        num_layers=args.num_layers,
        dropout=args.dropout
    )
    
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Parameters: {num_params:,}")
    
    # Rule of thumb: need ~10 examples per 1000 parameters
    recommended_examples = num_params // 1000 * 10
    if train_size < recommended_examples:
        print(f"   ⚠️  Model may be too large for dataset size")
        print(f"   Recommended: {recommended_examples}+ examples for this model size")
        print(f"   Try: --embed-size {args.embed_size//2} --hidden-size {args.hidden_size//2}")
    
    # Create trainer with early stopping
    print("\n🏋️  Initializing trainer...")
    trainer = Trainer(
        model=model,
        vocab=vocab,
        device=device,
        learning_rate=args.lr
    )
    
    # Modify scheduler for early stopping
    trainer.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        trainer.optimizer, mode='min', factor=0.5, patience=args.patience//3, verbose=True
    )
    
    # Create teacher forcing schedule
    tf_schedule = create_teacher_forcing_schedule(
        args.tf_initial, args.tf_final, args.tf_decay
    )
    
    # Train with early stopping
    print("\n" + "="*70)
    print("🚀 TRAINING")
    print("="*70)
    print(f"\nWill stop early if no improvement for {args.patience} epochs")
    print("Watch for overfitting (train loss << val loss)\n")
    
    best_val_loss = float('inf')
    epochs_no_improve = 0
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        # Train
        tf_ratio = tf_schedule(epoch)
        train_loss = trainer.train_epoch(train_loader, tf_ratio)
        trainer.history['train_loss'].append(train_loss)
        
        # Validate
        val_loss, val_acc = trainer.validate(val_loader)
        trainer.history['val_loss'].append(val_loss)
        trainer.history['val_accuracy'].append(val_acc)
        
        # Learning rate scheduling
        trainer.scheduler.step(val_loss)
        
        # Print stats
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss:   {val_loss:.4f}")
        print(f"  Val Acc:    {val_acc:.4f}")
        print(f"  TF Ratio:   {tf_ratio:.2f}")
        
        # Check for improvement
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            trainer.history['best_val_loss'] = val_loss
            trainer.history['best_epoch'] = epoch
            trainer.save_checkpoint(f'checkpoints/best_model_{args.output_name}.pt')
            epochs_no_improve = 0
            print("  ✓ New best model saved!")
        else:
            epochs_no_improve += 1
            print(f"  No improvement for {epochs_no_improve} epoch(s)")
        
        # Early stopping
        if epochs_no_improve >= args.patience:
            print(f"\n🛑 Early stopping after {epoch+1} epochs (no improvement for {args.patience} epochs)")
            break
        
        # Warning for overfitting
        if train_loss < val_loss - 1.0:
            print(f"  ⚠️  Overfitting detected (train: {train_loss:.2f}, val: {val_loss:.2f})")
    
    print("\n" + "="*70)
    print("✅ Training complete!")
    print(f"Best epoch: {trainer.history['best_epoch']+1} with val loss: {best_val_loss:.4f}")
    print("="*70)
    
    # Plot
    trainer.plot_training_curves(
        save_path=f'results/training_curves_{args.output_name}.png'
    )
    
    # Load best and evaluate
    print("\n📊 Loading best model for evaluation...")
    trainer.load_checkpoint(f'checkpoints/best_model_{args.output_name}.pt')
    
    test_results = evaluate_model(
        model=trainer.model,
        test_loader=test_loader,
        vocab=vocab,
        device=device
    )
    
    print_evaluation_results(test_results)
    
    # Save results
    import json
    results_path = f'results/test_results_{args.output_name}.json'
    json_results = {
        'config': vars(args),
        'dataset_size': len(data['concepts']),
        'training_size': train_size,
        'phoneme_accuracy': float(test_results['phoneme_accuracy']),
        'sequence_accuracy': float(test_results['sequence_accuracy']),
        'avg_edit_distance': float(test_results['avg_edit_distance']),
        'best_epoch': trainer.history['best_epoch'],
        'final_val_loss': best_val_loss,
        'predictions': test_results['predictions'][:20]
    }
    
    with open(results_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    
    print(f"\n💾 Results saved to {results_path}")
    
    # Final summary
    print("\n" + "="*70)
    print("📈 FINAL SUMMARY")
    print("="*70)
    print(f"Phoneme Accuracy:  {test_results['phoneme_accuracy']:.2%}")
    print(f"Sequence Accuracy: {test_results['sequence_accuracy']:.2%}")
    print(f"Edit Distance:     {test_results['avg_edit_distance']:.2f}")
    print(f"Best Epoch:        {trainer.history['best_epoch']+1}/{epoch+1}")
    print("="*70)
    
    # Recommendations
    print("\n💡 Recommendations:")
    if test_results['phoneme_accuracy'] < 0.4:
        print("   • Model is struggling. Try:")
        print("     --preset tiny (smaller model)")
        print("     --dropout 0.5 (more regularization)")
        print("     --tf-final 0.9 (keep teacher forcing high)")
    elif test_results['phoneme_accuracy'] < 0.6:
        print("   • Decent progress. Try:")
        print("     --epochs 100 (train longer)")
        print("     --hidden-size 96 (slightly bigger model)")
    else:
        print("   • Great results! Consider:")
        print("     --preset medium or --preset large")
        print("     Add more data for even better performance")
    print()


if __name__ == "__main__":
    main()
