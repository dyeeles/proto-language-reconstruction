"""
Training script for Latin reconstruction model.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import os
import json
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns

from models.seq2seq_model import LatinReconstructionModel
from utils.phoneme_utils import PhonemeVocab


def _edit_distance(seq1, seq2):
    """Calculate Levenshtein edit distance between two sequences."""
    len1, len2 = len(seq1), len(seq2)
    dp = [[0] * (len2 + 1) for _ in range(len1 + 1)]
    
    for i in range(len1 + 1):
        dp[i][0] = i
    for j in range(len2 + 1):
        dp[0][j] = j
    
    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            if seq1[i-1] == seq2[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
    
    return dp[len1][len2]


class Trainer:
    """Handles training, validation, and evaluation."""
    
    def __init__(self, model: LatinReconstructionModel, vocab: PhonemeVocab,
                 device: torch.device, learning_rate: float = 0.001):
        self.model = model.to(device)
        self.vocab = vocab
        self.device = device
        
        # Loss function (ignore padding)
        self.criterion = nn.CrossEntropyLoss(ignore_index=vocab.phoneme2idx['<PAD>'])
        
        # Optimizer
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=3, verbose=True
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_accuracy': [],
            'best_val_loss': float('inf'),
            'best_epoch': 0
        }
        
    def train_epoch(self, train_loader: DataLoader, 
                   teacher_forcing_ratio: float = 0.5) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        
        pbar = tqdm(train_loader, desc="Training")
        for batch in pbar:
            # Move to device
            source_seqs = [seq.to(self.device) for seq in batch['source_seqs']]
            source_lengths = [lengths.to(self.device) for lengths in batch['source_lengths']]
            target_input = batch['target_input'].to(self.device)
            target_output = batch['target_output'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs, _ = self.model(source_seqs, source_lengths, target_input, 
                                   teacher_forcing_ratio)
            
            # Calculate loss
            # Reshape for cross entropy: (batch * seq_len, vocab_size)
            outputs = outputs.reshape(-1, outputs.size(-1))
            target_output = target_output.reshape(-1)
            
            loss = self.criterion(outputs, target_output)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        return total_loss / len(train_loader)
    
    def validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        """Validate the model."""
        self.model.eval()
        total_loss = 0
        total_correct = 0
        total_phonemes = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                # Move to device
                source_seqs = [seq.to(self.device) for seq in batch['source_seqs']]
                source_lengths = [lengths.to(self.device) for lengths in batch['source_lengths']]
                target_input = batch['target_input'].to(self.device)
                target_output = batch['target_output'].to(self.device)
                target_lengths = batch['target_lengths']
                
                # Forward pass (no teacher forcing)
                outputs, _ = self.model(source_seqs, source_lengths, target_input, 
                                       teacher_forcing_ratio=0.0)
                
                # Calculate loss
                outputs_flat = outputs.reshape(-1, outputs.size(-1))
                target_flat = target_output.reshape(-1)
                loss = self.criterion(outputs_flat, target_flat)
                total_loss += loss.item()
                
                # Calculate accuracy (only on non-padding positions)
                predictions = outputs.argmax(dim=-1)
                for i, length in enumerate(target_lengths):
                    pred_seq = predictions[i, :length]
                    true_seq = target_output[i, :length]
                    total_correct += (pred_seq == true_seq).sum().item()
                    total_phonemes += length.item()
        
        avg_loss = total_loss / len(val_loader)
        accuracy = total_correct / total_phonemes if total_phonemes > 0 else 0
        
        return avg_loss, accuracy
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader,
             num_epochs: int, save_dir: str = 'checkpoints',
             teacher_forcing_schedule: callable = None):
        """Full training loop."""
        os.makedirs(save_dir, exist_ok=True)
        
        print("\n" + "="*60)
        print("Starting Training")
        print("="*60)
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            
            # Determine teacher forcing ratio
            if teacher_forcing_schedule is not None:
                tf_ratio = teacher_forcing_schedule(epoch)
            else:
                tf_ratio = 0.5
            
            # Train
            train_loss = self.train_epoch(train_loader, tf_ratio)
            self.history['train_loss'].append(train_loss)
            
            # Validate
            val_loss, val_acc = self.validate(val_loader)
            self.history['val_loss'].append(val_loss)
            self.history['val_accuracy'].append(val_acc)
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            
            # Print stats
            print(f"\n  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss:   {val_loss:.4f}")
            print(f"  Val Acc:    {val_acc:.4f}")
            print(f"  TF Ratio:   {tf_ratio:.2f}")
            
            # Save best model
            if val_loss < self.history['best_val_loss']:
                self.history['best_val_loss'] = val_loss
                self.history['best_epoch'] = epoch
                self.save_checkpoint(os.path.join(save_dir, 'best_model.pt'))
                print(f"  ✓ New best model saved!")
            
            # Save checkpoint every 5 epochs
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(
                    os.path.join(save_dir, f'checkpoint_epoch_{epoch+1}.pt')
                )
        
        print("\n" + "="*60)
        print("Training Complete!")
        print(f"Best validation loss: {self.history['best_val_loss']:.4f} (epoch {self.history['best_epoch']+1})")
        print("="*60)
    
    def save_checkpoint(self, filepath: str):
        """Save model checkpoint."""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history
        }
        torch.save(checkpoint, filepath)
    
    def load_checkpoint(self, filepath: str):
        """Load model checkpoint."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint['history']
        print(f"Loaded checkpoint from {filepath}")
    
    def plot_training_curves(self, save_path: str = None):
        """Plot training curves."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss curves
        epochs = range(1, len(self.history['train_loss']) + 1)
        ax1.plot(epochs, self.history['train_loss'], label='Train Loss', marker='o')
        ax1.plot(epochs, self.history['val_loss'], label='Val Loss', marker='s')
        ax1.axvline(x=self.history['best_epoch']+1, color='r', linestyle='--', 
                   label='Best Model', alpha=0.7)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy curve
        ax2.plot(epochs, self.history['val_accuracy'], label='Val Accuracy', 
                marker='s', color='green')
        ax2.axvline(x=self.history['best_epoch']+1, color='r', linestyle='--', 
                   label='Best Model', alpha=0.7)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Validation Phoneme Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training curves saved to {save_path}")
        else:
            plt.show()
        
        plt.close()


def evaluate_model(model: LatinReconstructionModel, test_loader: DataLoader,
                  vocab: PhonemeVocab, device: torch.device) -> Dict:
    """
    Comprehensive evaluation of the model.
    
    Returns dictionary with various metrics.
    """
    model.eval()
    
    results = {
        'phoneme_accuracy': 0,
        'sequence_accuracy': 0,
        'edit_distances': [],
        'predictions': [],
        'position_accuracies': {},
        'phoneme_confusions': {}
    }
    
    total_correct_phonemes = 0
    total_phonemes = 0
    total_correct_sequences = 0
    total_sequences = 0
    
    position_correct = {}
    position_total = {}
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            # Move to device
            source_seqs = [seq.to(device) for seq in batch['source_seqs']]
            source_lengths = [lengths.to(device) for lengths in batch['source_lengths']]
            target_input = batch['target_input'].to(device)
            target_output = batch['target_output'].to(device)
            target_lengths = batch['target_lengths']
            concepts = batch['concepts']
            
            # Forward pass
            outputs, attention_weights = model(source_seqs, source_lengths, 
                                              target_input, teacher_forcing_ratio=0.0)
            predictions = outputs.argmax(dim=-1)
            
            # Process each sequence in batch
            for i in range(len(concepts)):
                length = target_lengths[i].item()
                pred_indices = predictions[i, :length].cpu().tolist()
                true_indices = target_output[i, :length].cpu().tolist()
                
                # Decode
                pred_phonemes = vocab.decode(pred_indices, remove_special=True)
                true_phonemes = vocab.decode(true_indices, remove_special=True)
                
                # Store prediction
                results['predictions'].append({
                    'concept': concepts[i],
                    'predicted': ' '.join(pred_phonemes),
                    'actual': ' '.join(true_phonemes)
                })
                
                # Sequence accuracy
                if pred_indices == true_indices:
                    total_correct_sequences += 1
                total_sequences += 1
                
                # Phoneme accuracy
                correct = sum(p == t for p, t in zip(pred_indices, true_indices))
                total_correct_phonemes += correct
                total_phonemes += length
                
                # Position-wise accuracy
                for pos, (p, t) in enumerate(zip(pred_indices, true_indices)):
                    if pos not in position_correct:
                        position_correct[pos] = 0
                        position_total[pos] = 0
                    if p == t:
                        position_correct[pos] += 1
                    position_total[pos] += 1
                
                # Edit distance
                edit_dist = _edit_distance(pred_indices, true_indices)
                results['edit_distances'].append(edit_dist)
    
    # Calculate final metrics
    results['phoneme_accuracy'] = total_correct_phonemes / total_phonemes
    results['sequence_accuracy'] = total_correct_sequences / total_sequences
    results['avg_edit_distance'] = np.mean(results['edit_distances'])
    
    # Position accuracies
    for pos in sorted(position_correct.keys()):
        results['position_accuracies'][pos] = position_correct[pos] / position_total[pos]
    
    return results


def print_evaluation_results(results: Dict):
    """Print formatted evaluation results."""
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    
    print(f"\nOverall Metrics:")
    print(f"  Phoneme Accuracy:  {results['phoneme_accuracy']:.4f}")
    print(f"  Sequence Accuracy: {results['sequence_accuracy']:.4f}")
    print(f"  Avg Edit Distance: {results['avg_edit_distance']:.2f}")
    
    print(f"\nPosition-wise Accuracy (first 10 positions):")
    for pos in sorted(list(results['position_accuracies'].keys())[:10]):
        acc = results['position_accuracies'][pos]
        print(f"  Position {pos}: {acc:.4f}")
    
    print(f"\nSample Predictions:")
    for i, pred in enumerate(results['predictions'][:10]):
        print(f"\n  {i+1}. Concept: {pred['concept']}")
        print(f"     Predicted: {pred['predicted']}")
        print(f"     Actual:    {pred['actual']}")
        match = "✓" if pred['predicted'] == pred['actual'] else "✗"
        print(f"     {match}")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    print("Training module loaded. Use main.py to run training.")
