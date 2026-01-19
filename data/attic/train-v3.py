"""
Improved Latin Reconstruction Training Script

Features:
- Automatically detects number of source languages from CSV
- Cross-language attention for better feature interaction
- Position and language embeddings
- Hybrid architecture: LSTM encoders + cross-attention + simple decoder
- Optimized for small-to-medium datasets (1K-10K examples)

Usage:
  python train_improved.py --data data/vocab.csv --epochs 100
  python train_improved.py --help  # See all options
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import argparse
import json
from pathlib import Path
from typing import List, Dict, Tuple
from tqdm import tqdm
import matplotlib.pyplot as plt


# ============================================================================
# Vocabulary and Data Processing
# ============================================================================

class PhonemeVocab:
    """Phoneme vocabulary with special tokens."""
    
    def __init__(self):
        self.phoneme_to_idx = {'<PAD>': 0, '<SOS>': 1, '<EOS>': 2, '<UNK>': 3}
        self.idx_to_phoneme = {0: '<PAD>', 1: '<SOS>', 2: '<EOS>', 3: '<UNK>'}
        self.next_idx = 4
        
    def build_vocab(self, phoneme_sequences: List[List[str]]):
        """Build vocabulary from phoneme sequences."""
        for sequence in phoneme_sequences:
            for phoneme in sequence:
                if phoneme not in self.phoneme_to_idx:
                    self.phoneme_to_idx[phoneme] = self.next_idx
                    self.idx_to_phoneme[self.next_idx] = phoneme
                    self.next_idx += 1
    
    @property
    def vocab_size(self):
        return len(self.phoneme_to_idx)
    
    def encode(self, phonemes: List[str]) -> List[int]:
        """Convert phoneme sequence to indices."""
        return [self.phoneme_to_idx.get(p, 3) for p in phonemes]
    
    def decode(self, indices: List[int]) -> List[str]:
        """Convert indices to phoneme sequence."""
        return [self.idx_to_phoneme[idx] for idx in indices 
                if idx not in [0, 1, 2]]  # Skip special tokens
    
    def save(self, path: str):
        """Save vocabulary to JSON."""
        with open(path, 'w') as f:
            json.dump({
                'phoneme_to_idx': self.phoneme_to_idx,
                'idx_to_phoneme': {int(k): v for k, v in self.idx_to_phoneme.items()}
            }, f, indent=2)
    
    def load(self, path: str):
        """Load vocabulary from JSON."""
        with open(path, 'r') as f:
            data = json.load(f)
            self.phoneme_to_idx = data['phoneme_to_idx']
            self.idx_to_phoneme = {int(k): v for k, v in data['idx_to_phoneme'].items()}
            self.next_idx = len(self.phoneme_to_idx)


def load_data_dynamic(csv_path: str) -> Dict:
    """
    Load CSV and automatically detect source languages.
    
    Expected format: concept, latin, <source_lang_1>, <source_lang_2>, ...
    The script automatically detects how many source languages are present.
    """
    df = pd.read_csv(csv_path)
    
    # First column should be 'concept', second should be 'latin'
    if 'concept' not in df.columns or 'latin' not in df.columns:
        raise ValueError("CSV must have 'concept' and 'latin' columns")
    
    # All other columns are source languages
    source_languages = [col for col in df.columns if col not in ['concept', 'latin']]
    
    if len(source_languages) == 0:
        raise ValueError("No source language columns found")
    
    print(f"✓ Detected {len(source_languages)} source languages: {', '.join(source_languages)}")
    
    # Parse phonemes (space-separated in CSV)
    data = {
        'concepts': df['concept'].tolist(),
        'source_languages': source_languages,
        'source_phonemes': [],
        'target_phonemes': []
    }
    
    # Parse source languages
    for _, row in df.iterrows():
        source_dict = {}
        for lang in source_languages:
            phonemes = row[lang].strip().split() if pd.notna(row[lang]) else []
            source_dict[lang] = phonemes
        data['source_phonemes'].append(source_dict)
    
    # Parse target (Latin)
    for latin_str in df['latin']:
        phonemes = latin_str.strip().split() if pd.notna(latin_str) else []
        data['target_phonemes'].append(phonemes)
    
    return data


# ============================================================================
# Dataset and DataLoader
# ============================================================================

class LatinReconstructionDataset(torch.utils.data.Dataset):
    """Dataset for Latin reconstruction."""
    
    def __init__(self, data: Dict, vocab: PhonemeVocab, indices: List[int]):
        self.vocab = vocab
        self.indices = indices
        self.concepts = [data['concepts'][i] for i in indices]
        self.source_languages = data['source_languages']
        self.source_phonemes = [data['source_phonemes'][i] for i in indices]
        self.target_phonemes = [data['target_phonemes'][i] for i in indices]
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        # Encode source languages
        source_seqs = []
        source_lengths = []
        for lang in self.source_languages:
            phonemes = self.source_phonemes[idx][lang]
            encoded = self.vocab.encode(phonemes)
            source_seqs.append(encoded)
            source_lengths.append(len(encoded))
        
        # Encode target (Latin)
        target_phonemes = self.target_phonemes[idx]
        target_encoded = self.vocab.encode(target_phonemes)
        
        return {
            'concept': self.concepts[idx],
            'source_seqs': source_seqs,
            'source_lengths': source_lengths,
            'target': target_encoded,
            'target_length': len(target_encoded)
        }


def collate_fn(batch):
    """Collate batch with padding."""
    num_sources = len(batch[0]['source_seqs'])
    batch_size = len(batch)
    
    # Find max lengths for each source language
    max_source_lens = [max(item['source_lengths'][i] for item in batch) 
                       for i in range(num_sources)]
    max_target_len = max(item['target_length'] for item in batch)
    
    # Pad source sequences
    source_seqs = []
    source_lengths = []
    for i in range(num_sources):
        padded = torch.zeros(batch_size, max_source_lens[i], dtype=torch.long)
        lengths = torch.zeros(batch_size, dtype=torch.long)
        for j, item in enumerate(batch):
            seq = item['source_seqs'][i]
            padded[j, :len(seq)] = torch.tensor(seq)
            lengths[j] = len(seq)
        source_seqs.append(padded)
        source_lengths.append(lengths)
    
    # Pad target sequences (need at least 2 columns for <SOS> and <EOS>)
    target_padded = torch.zeros(batch_size, max(max_target_len + 2, 2), dtype=torch.long)
    target_padded[:, 0] = 1  # <SOS>
    
    for i, item in enumerate(batch):
        target = item['target']
        if len(target) > 0:
            target_padded[i, 1:len(target)+1] = torch.tensor(target)
        target_padded[i, len(target)+1] = 2  # <EOS>
    
    return {
        'concepts': [item['concept'] for item in batch],
        'source_seqs': source_seqs,
        'source_lengths': source_lengths,
        'target': target_padded,
        'target_lengths': torch.tensor([item['target_length'] + 1 for item in batch])
    }


def create_dataloaders(data: Dict, vocab: PhonemeVocab, batch_size: int = 32,
                       train_split: float = 0.7, val_split: float = 0.15,
                       seed: int = 42):
    """Create train/val/test dataloaders."""
    np.random.seed(seed)
    n_samples = len(data['concepts'])
    indices = np.random.permutation(n_samples)
    
    train_size = int(train_split * n_samples)
    val_size = int(val_split * n_samples)
    
    train_indices = indices[:train_size].tolist()
    val_indices = indices[train_size:train_size + val_size].tolist()
    test_indices = indices[train_size + val_size:].tolist()
    
    train_dataset = LatinReconstructionDataset(data, vocab, train_indices)
    val_dataset = LatinReconstructionDataset(data, vocab, val_indices)
    test_dataset = LatinReconstructionDataset(data, vocab, test_indices)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
    )
    
    return train_loader, val_loader, test_loader


# ============================================================================
# Model Architecture
# ============================================================================

class LanguageEncoder(nn.Module):
    """
    Encoder for a single source language with position and language embeddings.
    """
    
    def __init__(self, vocab_size: int, embed_size: int, hidden_size: int, 
                 lang_id: int, max_len: int = 200, dropout: float = 0.3):
        super().__init__()
        self.lang_id = lang_id
        
        # Embeddings
        self.phoneme_embed = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        self.lang_embed = nn.Embedding(20, 32)  # Up to 20 languages
        self.position_embed = nn.Embedding(max_len, 32)
        
        # LSTM encoder
        self.lstm = nn.LSTM(
            embed_size + 64,  # phoneme + lang + position
            hidden_size,
            batch_first=True,
            dropout=dropout if dropout > 0 else 0
        )
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, lengths):
        """
        Args:
            x: [batch, seq_len] phoneme indices
            lengths: [batch] actual lengths
        Returns:
            output: [batch, seq_len, hidden]
            final_hidden: [batch, hidden]
        """
        batch_size, seq_len = x.shape
        
        # Phoneme embeddings
        phoneme_emb = self.phoneme_embed(x)  # [batch, seq_len, embed]
        
        # Language embedding (same for all positions)
        lang_ids = torch.full((batch_size, seq_len), self.lang_id, 
                              device=x.device, dtype=torch.long)
        lang_emb = self.lang_embed(lang_ids)  # [batch, seq_len, 32]
        
        # Position embeddings
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.position_embed(positions)  # [batch, seq_len, 32]
        
        # Concatenate all embeddings
        combined = torch.cat([phoneme_emb, lang_emb, pos_emb], dim=-1)
        combined = self.dropout(combined)
        
        # LSTM
        packed = nn.utils.rnn.pack_padded_sequence(
            combined, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        output, (hidden, _) = self.lstm(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True)
        
        # Final hidden state
        final_hidden = hidden[-1]  # [batch, hidden]
        
        return output, final_hidden


class CrossLanguageAttention(nn.Module):
    """
    Cross-language attention to let source languages interact.
    Each language can attend to representations from other languages.
    """
    
    def __init__(self, hidden_size: int, num_heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, language_encodings):
        """
        Args:
            language_encodings: List of [batch, hidden] tensors (one per language)
        Returns:
            attended: [batch, num_langs, hidden]
        """
        # Stack into [batch, num_langs, hidden]
        stacked = torch.stack(language_encodings, dim=1)
        
        # Self-attention across languages
        attended, _ = self.attention(stacked, stacked, stacked)
        
        # Residual + norm
        output = self.norm(stacked + self.dropout(attended))
        
        return output


class ImprovedDecoder(nn.Module):
    """
    Decoder with attention over concatenated source language features.
    """
    
    def __init__(self, vocab_size: int, embed_size: int, hidden_size: int,
                 num_sources: int, dropout: float = 0.3):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_sources = num_sources
        
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        
        # Context from all languages
        context_size = hidden_size * num_sources
        
        # LSTM decoder
        self.lstm = nn.LSTM(
            embed_size + context_size,
            hidden_size,
            batch_first=True,
            dropout=dropout if dropout > 0 else 0
        )
        
        # Output projection
        self.out = nn.Linear(hidden_size, vocab_size)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, target_input, language_contexts):
        """
        Args:
            target_input: [batch, seq_len] target phoneme indices
            language_contexts: [batch, num_langs, hidden] attended language features
        Returns:
            logits: [batch, seq_len, vocab_size]
        """
        batch_size, seq_len = target_input.shape
        
        # Flatten language contexts
        context = language_contexts.reshape(batch_size, -1)  # [batch, num_langs * hidden]
        
        # Repeat for each time step
        context_repeated = context.unsqueeze(1).expand(-1, seq_len, -1)
        
        # Embed target
        embedded = self.embedding(target_input)
        embedded = self.dropout(embedded)
        
        # Concatenate context
        lstm_input = torch.cat([embedded, context_repeated], dim=-1)
        
        # LSTM
        lstm_out, _ = self.lstm(lstm_input)
        lstm_out = self.dropout(lstm_out)
        
        # Project to vocabulary
        logits = self.out(lstm_out)
        
        return logits


class ImprovedLatinReconstructor(nn.Module):
    """
    Improved Latin reconstruction model with:
    - Language-specific encoders with position/language embeddings
    - Cross-language attention
    - Context-aware decoder
    """
    
    def __init__(self, vocab_size: int, embed_size: int, hidden_size: int,
                 num_sources: int, dropout: float = 0.3, num_heads: int = 4):
        super().__init__()
        
        self.num_sources = num_sources
        
        # One encoder per source language
        self.encoders = nn.ModuleList([
            LanguageEncoder(vocab_size, embed_size, hidden_size, lang_id=i, dropout=dropout)
            for i in range(num_sources)
        ])
        
        # Cross-language attention
        self.cross_attention = CrossLanguageAttention(hidden_size, num_heads, dropout)
        
        # Decoder
        self.decoder = ImprovedDecoder(vocab_size, embed_size, hidden_size, 
                                       num_sources, dropout)
        
    def forward(self, source_seqs, source_lengths, target_input):
        """
        Args:
            source_seqs: List of [batch, seq_len] tensors (one per language)
            source_lengths: List of [batch] length tensors
            target_input: [batch, target_len] target phoneme indices
        Returns:
            logits: [batch, target_len, vocab_size]
        """
        # Encode each source language
        language_hiddens = []
        for i, (encoder, seq, lengths) in enumerate(zip(self.encoders, source_seqs, source_lengths)):
            _, hidden = encoder(seq, lengths)
            language_hiddens.append(hidden)
        
        # Cross-language attention
        attended_contexts = self.cross_attention(language_hiddens)
        
        # Decode
        logits = self.decoder(target_input, attended_contexts)
        
        return logits


# ============================================================================
# Training and Evaluation
# ============================================================================

class Trainer:
    """Trainer for Latin reconstruction model."""
    
    def __init__(self, model, vocab, device, learning_rate=0.001):
        self.model = model.to(device)
        self.vocab = vocab
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_accuracy': []
        }
    
    def train_epoch(self, train_loader, teacher_forcing_ratio=0.9):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        
        for batch in tqdm(train_loader, desc="Training", leave=False):
            source_seqs = [seq.to(self.device) for seq in batch['source_seqs']]
            source_lengths = [lengths.to(self.device) for lengths in batch['source_lengths']]
            target = batch['target'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            # Teacher forcing: use ground truth as input
            target_input = target[:, :-1]  # All but last token
            target_output = target[:, 1:]   # All but first token
            
            logits = self.model(source_seqs, source_lengths, target_input)
            
            # Compute loss
            loss = self.criterion(
                logits.reshape(-1, logits.size(-1)),
                target_output.reshape(-1)
            )
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def validate(self, val_loader):
        """Validate model."""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating", leave=False):
                source_seqs = [seq.to(self.device) for seq in batch['source_seqs']]
                source_lengths = [lengths.to(self.device) for lengths in batch['source_lengths']]
                target = batch['target'].to(self.device)
                
                target_input = target[:, :-1]
                target_output = target[:, 1:]
                
                logits = self.model(source_seqs, source_lengths, target_input)
                
                loss = self.criterion(
                    logits.reshape(-1, logits.size(-1)),
                    target_output.reshape(-1)
                )
                total_loss += loss.item()
                
                # Accuracy
                predictions = logits.argmax(dim=-1)
                mask = target_output != 0
                correct += ((predictions == target_output) & mask).sum().item()
                total += mask.sum().item()
        
        avg_loss = total_loss / len(val_loader)
        accuracy = correct / total if total > 0 else 0
        
        return avg_loss, accuracy
    
    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history
        }, path)
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint.get('history', self.history)
    
    def plot_training_curves(self, save_path: str = None):
        """Plot training curves."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss
        ax1.plot(self.history['train_loss'], label='Train')
        ax1.plot(self.history['val_loss'], label='Validation')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training & Validation Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy
        ax2.plot(self.history['val_accuracy'])
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Validation Accuracy')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"📊 Training curves saved to {save_path}")
        else:
            plt.show()
        
        plt.close()


def evaluate_model(model, test_loader, vocab, device):
    """Comprehensive evaluation."""
    model.eval()
    
    results = {
        'predictions': [],
        'total_phonemes': 0,
        'correct_phonemes': 0,
        'total_sequences': 0,
        'correct_sequences': 0,
        'edit_distances': []
    }
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            source_seqs = [seq.to(device) for seq in batch['source_seqs']]
            source_lengths = [lengths.to(device) for lengths in batch['source_lengths']]
            target = batch['target'].to(device)
            
            batch_size = target.size(0)
            max_len = 50
            
            # Greedy decoding
            decoder_input = torch.ones(batch_size, 1, dtype=torch.long, device=device)  # <SOS>
            
            for _ in range(max_len):
                logits = model(source_seqs, source_lengths, decoder_input)
                next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                decoder_input = torch.cat([decoder_input, next_token], dim=1)
                
                # Stop if all sequences have EOS
                if (next_token == 2).all():
                    break
            
            # Decode predictions
            predictions = decoder_input[:, 1:].cpu().numpy()  # Skip <SOS>
            targets = target[:, 1:].cpu().numpy()  # Skip <SOS>
            
            for i in range(batch_size):
                pred_phonemes = vocab.decode(predictions[i].tolist())
                target_phonemes = vocab.decode(targets[i].tolist())
                
                # Phoneme accuracy
                min_len = min(len(pred_phonemes), len(target_phonemes))
                correct = sum(p == t for p, t in zip(pred_phonemes, target_phonemes))
                results['correct_phonemes'] += correct
                results['total_phonemes'] += len(target_phonemes)
                
                # Sequence accuracy
                if pred_phonemes == target_phonemes:
                    results['correct_sequences'] += 1
                results['total_sequences'] += 1
                
                # Edit distance
                edit_dist = levenshtein_distance(pred_phonemes, target_phonemes)
                results['edit_distances'].append(edit_dist)
                
                # Store sample predictions
                if len(results['predictions']) < 20:
                    results['predictions'].append({
                        'concept': batch['concepts'][i],
                        'predicted': ' '.join(pred_phonemes),
                        'actual': ' '.join(target_phonemes),
                        'correct': pred_phonemes == target_phonemes
                    })
    
    results['phoneme_accuracy'] = results['correct_phonemes'] / results['total_phonemes']
    results['sequence_accuracy'] = results['correct_sequences'] / results['total_sequences']
    results['avg_edit_distance'] = np.mean(results['edit_distances'])
    
    return results


def levenshtein_distance(s1, s2):
    """Compute Levenshtein edit distance."""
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


def print_evaluation_results(results):
    """Print formatted evaluation results."""
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    print(f"\nOverall Metrics:")
    print(f"  Phoneme Accuracy:  {results['phoneme_accuracy']:.4f}")
    print(f"  Sequence Accuracy: {results['sequence_accuracy']:.4f}")
    print(f"  Avg Edit Distance: {results['avg_edit_distance']:.2f}")
    
    print(f"\nSample Predictions:")
    for i, pred in enumerate(results['predictions'][:10], 1):
        status = "✓" if pred['correct'] else "✗"
        print(f"  {i}. Concept: {pred['concept']}")
        print(f"     Predicted: {pred['predicted']}")
        print(f"     Actual:    {pred['actual']}")
        print(f"     {status}")
    print("="*70)


# ============================================================================
# Main Training Loop
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description='Train improved Latin reconstruction model',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument('--data', type=str, required=True,
                       help='Path to CSV file with cognate data')
    parser.add_argument('--embed-size', type=int, default=96,
                       help='Embedding dimension')
    parser.add_argument('--hidden-size', type=int, default=192,
                       help='Hidden layer size')
    parser.add_argument('--num-heads', type=int, default=4,
                       help='Number of attention heads')
    parser.add_argument('--dropout', type=float, default=0.35,
                       help='Dropout rate')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--patience', type=int, default=20,
                       help='Early stopping patience')
    parser.add_argument('--tf-ratio', type=float, default=0.9,
                       help='Teacher forcing ratio')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--output-name', type=str, default='improved',
                       help='Output file prefix')
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    print("\n" + "="*70)
    print("IMPROVED LATIN RECONSTRUCTION MODEL")
    print("="*70)
    print(f"\n📊 Configuration:")
    print(f"   Dataset: {args.data}")
    print(f"   Architecture: embed={args.embed_size}, hidden={args.hidden_size}")
    print(f"   Cross-attention heads: {args.num_heads}")
    print(f"   Training: epochs={args.epochs}, batch={args.batch_size}, lr={args.lr}")
    print(f"   Dropout: {args.dropout}, Patience: {args.patience}")
    print("="*70)
    
    # Setup
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Device: {device}")
    
    # Create output directories
    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # Load data
    print(f"\n📁 Loading data from {args.data}...")
    data = load_data_dynamic(args.data)
    num_sources = len(data['source_languages'])
    print(f"   Total examples: {len(data['concepts'])}")
    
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
    print(f"   Vocabulary size: {vocab.vocab_size} phonemes")
    
    # Create dataloaders
    print("\n📦 Creating dataloaders...")
    train_loader, val_loader, test_loader = create_dataloaders(
        data, vocab, batch_size=args.batch_size, seed=args.seed
    )
    print(f"   Training:   {len(train_loader.dataset)} examples")
    print(f"   Validation: {len(val_loader.dataset)} examples")
    print(f"   Test:       {len(test_loader.dataset)} examples")
    
    # Create model
    print(f"\n🤖 Creating model with {num_sources} source languages...")
    model = ImprovedLatinReconstructor(
        vocab_size=vocab.vocab_size,
        embed_size=args.embed_size,
        hidden_size=args.hidden_size,
        num_sources=num_sources,
        dropout=args.dropout,
        num_heads=args.num_heads
    )
    
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Parameters: {num_params:,}")
    
    # Trainer
    trainer = Trainer(model, vocab, device, learning_rate=args.lr)
    
    # Training loop
    print("\n" + "="*70)
    print("🚀 TRAINING")
    print("="*70)
    
    best_val_loss = float('inf')
    epochs_no_improve = 0
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        # Train
        train_loss = trainer.train_epoch(train_loader, teacher_forcing_ratio=args.tf_ratio)
        trainer.history['train_loss'].append(train_loss)
        
        # Validate
        val_loss, val_acc = trainer.validate(val_loader)
        trainer.history['val_loss'].append(val_loss)
        trainer.history['val_accuracy'].append(val_acc)
        
        # Learning rate scheduling
        trainer.scheduler.step(val_loss)
        
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss:   {val_loss:.4f}")
        print(f"  Val Acc:    {val_acc:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            trainer.history['best_val_loss'] = val_loss
            trainer.history['best_epoch'] = epoch
            trainer.save_checkpoint(f'checkpoints/best_model_{args.output_name}.pt')
            epochs_no_improve = 0
            print("  ✓ New best model!")
        else:
            epochs_no_improve += 1
            print(f"  No improvement for {epochs_no_improve} epoch(s)")
        
        # Early stopping
        if epochs_no_improve >= args.patience:
            print(f"\n🛑 Early stopping after {epoch+1} epochs")
            break
    
    print("\n" + "="*70)
    print("✅ Training complete!")
    print(f"Best epoch: {trainer.history['best_epoch']+1} with val loss: {best_val_loss:.4f}")
    print("="*70)
    
    # Plot curves
    trainer.plot_training_curves(f'results/training_curves_{args.output_name}.png')
    
    # Evaluate
    print("\n📊 Evaluating on test set...")
    trainer.load_checkpoint(f'checkpoints/best_model_{args.output_name}.pt')
    test_results = evaluate_model(trainer.model, test_loader, vocab, device)
    
    print_evaluation_results(test_results)
    
    # Save results
    results_path = f'results/test_results_{args.output_name}.json'
    with open(results_path, 'w') as f:
        json.dump({
            'config': vars(args),
            'num_sources': num_sources,
            'source_languages': data['source_languages'],
            'phoneme_accuracy': float(test_results['phoneme_accuracy']),
            'sequence_accuracy': float(test_results['sequence_accuracy']),
            'avg_edit_distance': float(test_results['avg_edit_distance']),
            'predictions': test_results['predictions']
        }, f, indent=2)
    
    print(f"\n💾 Results saved to {results_path}")
    
    # Final summary
    print("\n" + "="*70)
    print("📈 FINAL SUMMARY")
    print("="*70)
    print(f"Source languages: {', '.join(data['source_languages'])}")
    print(f"Phoneme Accuracy:  {test_results['phoneme_accuracy']:.2%}")
    print(f"Sequence Accuracy: {test_results['sequence_accuracy']:.2%}")
    print(f"Edit Distance:     {test_results['avg_edit_distance']:.2f}")
    print("="*70)


if __name__ == "__main__":
    main()
