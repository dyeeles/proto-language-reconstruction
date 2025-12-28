"""
Main script to run the Latin reconstruction project.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
from utils.phoneme_utils import load_and_process_data, PhonemeVocab, print_data_statistics
from utils.dataset import create_dataloaders
from models.seq2seq_model import LatinReconstructionModel
from models.trainer import Trainer, evaluate_model, print_evaluation_results


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    

def teacher_forcing_schedule(epoch: int) -> float:
    """
    Decrease teacher forcing ratio over time.
    Start at 0.9, decrease to 0.1 by epoch 20.
    """
    initial_ratio = 0.9
    final_ratio = 0.1
    decay_epochs = 20
    
    if epoch >= decay_epochs:
        return final_ratio
    
    ratio = initial_ratio - (initial_ratio - final_ratio) * (epoch / decay_epochs)
    return ratio


def main():
    # Configuration
    CONFIG = {
        'data_path': 'data/swadesh_ipa.csv',
        'batch_size': 8,
        'embed_size': 128,
        'hidden_size': 256,
        'num_layers': 2,
        'dropout': 0.3,
        'learning_rate': 0.001,
        'num_epochs': 30,
        'train_split': 0.7,
        'val_split': 0.15,
        'seed': 42,
        'save_dir': 'checkpoints',
        'results_dir': 'results'
    }
    
    # Create directories
    os.makedirs(CONFIG['save_dir'], exist_ok=True)
    os.makedirs(CONFIG['results_dir'], exist_ok=True)
    
    # Set seed
    set_seed(CONFIG['seed'])
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    print("\n" + "="*60)
    print("LATIN RECONSTRUCTION PROJECT")
    print("="*60)
    
    # Load and process data
    print("\nLoading data...")
    data = load_and_process_data(CONFIG['data_path'])
    
    # Build vocabulary
    print("\nBuilding vocabulary...")
    all_phonemes = []
    for source_dict in data['source_phonemes']:
        for phonemes in source_dict.values():
            all_phonemes.append(phonemes)
    all_phonemes.extend(data['target_phonemes'])
    
    vocab = PhonemeVocab()
    vocab.build_vocab(all_phonemes)
    
    # Save vocabulary
    vocab_path = os.path.join(CONFIG['save_dir'], 'vocab.json')
    vocab.save(vocab_path)
    print(f"Vocabulary saved to {vocab_path}")
    
    # Print statistics
    print_data_statistics(data, vocab)
    
    # Create dataloaders
    print("\nCreating dataloaders...")
    train_loader, val_loader, test_loader = create_dataloaders(
        data, vocab,
        batch_size=CONFIG['batch_size'],
        train_split=CONFIG['train_split'],
        val_split=CONFIG['val_split'],
        seed=CONFIG['seed']
    )
    
    # Create model
    print("\nInitializing model...")
    num_sources = len(data['source_languages'])
    model = LatinReconstructionModel(
        vocab_size=vocab.vocab_size,
        embed_size=CONFIG['embed_size'],
        hidden_size=CONFIG['hidden_size'],
        num_sources=num_sources,
        num_layers=CONFIG['num_layers'],
        dropout=CONFIG['dropout']
    )
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model has {num_params:,} trainable parameters")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        vocab=vocab,
        device=device,
        learning_rate=CONFIG['learning_rate']
    )
    
    # Train
    print("\n" + "="*60)
    print("TRAINING")
    print("="*60)
    
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=CONFIG['num_epochs'],
        save_dir=CONFIG['save_dir'],
        teacher_forcing_schedule=teacher_forcing_schedule
    )
    
    # Plot training curves
    print("\nPlotting training curves...")
    trainer.plot_training_curves(
        save_path=os.path.join(CONFIG['results_dir'], 'training_curves.png')
    )
    
    # Load best model
    print("\nLoading best model for evaluation...")
    best_model_path = os.path.join(CONFIG['save_dir'], 'best_model.pt')
    trainer.load_checkpoint(best_model_path)
    
    # Evaluate on test set
    print("\n" + "="*60)
    print("TESTING")
    print("="*60)
    
    test_results = evaluate_model(
        model=trainer.model,
        test_loader=test_loader,
        vocab=vocab,
        device=device
    )
    
    # Print results
    print_evaluation_results(test_results)
    
    # Save results
    import json
    results_path = os.path.join(CONFIG['results_dir'], 'test_results.json')
    
    # Convert to JSON-serializable format
    json_results = {
        'phoneme_accuracy': float(test_results['phoneme_accuracy']),
        'sequence_accuracy': float(test_results['sequence_accuracy']),
        'avg_edit_distance': float(test_results['avg_edit_distance']),
        'position_accuracies': {int(k): float(v) for k, v in test_results['position_accuracies'].items()},
        'predictions': test_results['predictions'][:20]  # Save first 20
    }
    
    with open(results_path, 'w') as f:
        json.dump(json_results, f, indent=2)
    print(f"\nResults saved to {results_path}")
    
    # Print final summary
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"\nBest model saved to: {best_model_path}")
    print(f"Training curves saved to: {os.path.join(CONFIG['results_dir'], 'training_curves.png')}")
    print(f"Test results saved to: {results_path}")
    print("\nFinal test metrics:")
    print(f"  Phoneme Accuracy:  {test_results['phoneme_accuracy']:.2%}")
    print(f"  Sequence Accuracy: {test_results['sequence_accuracy']:.2%}")
    print("="*60)


if __name__ == "__main__":
    main()
