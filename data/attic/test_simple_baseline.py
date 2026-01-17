"""
Simple Baseline Model - No Attention

This uses a simpler architecture to test if the task is even learnable with 207 examples.
Instead of complex attention, it just concatenates all inputs.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import numpy as np
from utils.phoneme_utils import load_and_process_data, PhonemeVocab
from utils.dataset import create_dataloaders
from models.trainer import Trainer, evaluate_model, print_evaluation_results


class SimpleEncoder(nn.Module):
    """Simple encoder without LSTM - just embeddings."""
    def __init__(self, vocab_size, embed_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        
    def forward(self, x):
        # Just embed and average
        embedded = self.embedding(x)  # [batch, seq_len, embed]
        # Average over sequence (handling padding)
        mask = (x != 0).float().unsqueeze(-1)
        summed = (embedded * mask).sum(dim=1)
        lengths = mask.sum(dim=1).clamp(min=1)
        averaged = summed / lengths
        return averaged  # [batch, embed]


class SimpleDecoder(nn.Module):
    """Simple decoder with LSTM but no attention."""
    def __init__(self, vocab_size, embed_size, hidden_size):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        # Input is embedding + concatenated encoder outputs
        self.lstm = nn.LSTM(embed_size + hidden_size * 4, hidden_size, batch_first=True)
        self.out = nn.Linear(hidden_size, vocab_size)
        
    def forward(self, target_input, encoder_contexts):
        # encoder_contexts: list of [batch, hidden_size]
        batch_size = target_input.size(0)
        seq_len = target_input.size(1)
        
        # Concatenate all encoder contexts
        context = torch.cat(encoder_contexts, dim=1)  # [batch, hidden_size * 4]
        
        # Repeat context for each timestep
        context_repeated = context.unsqueeze(1).repeat(1, seq_len, 1)  # [batch, seq_len, hidden*4]
        
        # Embed target
        embedded = self.embedding(target_input)  # [batch, seq_len, embed]
        
        # Concatenate
        lstm_input = torch.cat([embedded, context_repeated], dim=2)
        
        # LSTM
        lstm_out, _ = self.lstm(lstm_input)
        
        # Output
        logits = self.out(lstm_out)
        
        return logits


class SimpleModel(nn.Module):
    """Simple baseline model for Latin reconstruction."""
    
    def __init__(self, vocab_size, embed_size=32, hidden_size=64, num_sources=4):
        super().__init__()
        
        self.num_sources = num_sources
        
        # Simple encoders (just embeddings + averaging)
        self.encoders = nn.ModuleList([
            SimpleEncoder(vocab_size, embed_size) for _ in range(num_sources)
        ])
        
        # Project to hidden size
        self.encoder_projection = nn.ModuleList([
            nn.Linear(embed_size, hidden_size) for _ in range(num_sources)
        ])
        
        self.decoder = SimpleDecoder(vocab_size, embed_size, hidden_size)
        
    def forward(self, source_seqs, source_lengths, target_input, teacher_forcing_ratio=0.5):
        # Encode all sources
        encoder_contexts = []
        for i, (encoder, proj) in enumerate(zip(self.encoders, self.encoder_projection)):
            context = encoder(source_seqs[i])  # [batch, embed]
            context = torch.relu(proj(context))  # [batch, hidden]
            encoder_contexts.append(context)
        
        # Decode
        logits = self.decoder(target_input, encoder_contexts)
        
        return logits, None  # No attention weights


def main():
    print("\n" + "="*70)
    print("SIMPLE BASELINE MODEL - NO ATTENTION")
    print("="*70)
    print("\nThis tests if the task is learnable at all with 207 examples.")
    print("Using a much simpler architecture:")
    print("  • No LSTM encoders (just embedding + average)")
    print("  • No attention mechanism")
    print("  • Just concatenate all 4 Romance languages")
    print("="*70)
    
    # Setup
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load data
    print("\n📁 Loading data...")
    data = load_and_process_data('data/vocab-full-ipa.csv')
    
    # Vocab
    all_phonemes = []
    for source_dict in data['source_phonemes']:
        for phonemes in source_dict.values():
            all_phonemes.append(phonemes)
    all_phonemes.extend(data['target_phonemes'])
    
    vocab = PhonemeVocab()
    vocab.build_vocab(all_phonemes)
    
    # Dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        data, vocab, batch_size=16, train_split=0.7, val_split=0.15, seed=42
    )
    
    print(f"   Training:   {len(train_loader.dataset)} examples")
    print(f"   Validation: {len(val_loader.dataset)} examples")
    print(f"   Test:       {len(test_loader.dataset)} examples")
    
    # Create simple model
    print("\n🤖 Creating simple baseline model...")
    model = SimpleModel(
        vocab_size=vocab.vocab_size,
        embed_size=64,
        hidden_size=128,
        num_sources=4
    )
    
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Parameters: {num_params:,} (vs ~1.5M in complex model)")
    
    # Trainer
    trainer = Trainer(model=model, vocab=vocab, device=device, learning_rate=0.001)
    
    # Train with constant high teacher forcing
    print("\n🚀 Training with constant teacher forcing (0.95)...")
    print("   Will train for 50 epochs with early stopping\n")
    
    best_val_loss = float('inf')
    patience = 15
    epochs_no_improve = 0
    
    for epoch in range(50):
        print(f"Epoch {epoch+1}/50")
        
        # Train
        train_loss = trainer.train_epoch(train_loader, teacher_forcing_ratio=0.95)
        trainer.history['train_loss'].append(train_loss)
        
        # Validate
        val_loss, val_acc = trainer.validate(val_loader)
        trainer.history['val_loss'].append(val_loss)
        trainer.history['val_accuracy'].append(val_acc)
        
        trainer.scheduler.step(val_loss)
        
        print(f"  Train: {train_loss:.4f} | Val: {val_loss:.4f} | Acc: {val_acc:.4f}")
        
        # Save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            trainer.history['best_val_loss'] = val_loss
            trainer.history['best_epoch'] = epoch
            trainer.save_checkpoint('checkpoints/best_model_simple.pt')
            epochs_no_improve = 0
            print("  ✓ New best!")
        else:
            epochs_no_improve += 1
        
        # Early stopping
        if epochs_no_improve >= patience:
            print(f"\n🛑 Early stopping after {epoch+1} epochs")
            break
    
    # Evaluate
    print("\n📊 Loading best model and evaluating...")
    trainer.load_checkpoint('checkpoints/best_model_simple.pt')
    
    test_results = evaluate_model(
        model=trainer.model,
        test_loader=test_loader,
        vocab=vocab,
        device=device
    )
    
    print_evaluation_results(test_results)
    
    # Analysis
    print("\n" + "="*70)
    print("📊 BASELINE ANALYSIS")
    print("="*70)
    print(f"\nSimple Model Results:")
    print(f"  Phoneme Accuracy:  {test_results['phoneme_accuracy']:.2%}")
    print(f"  Sequence Accuracy: {test_results['sequence_accuracy']:.2%}")
    print(f"  Best Epoch:        {trainer.history['best_epoch']+1}")
    
    print(f"\nPrevious Complex Model:")
    print(f"  Phoneme Accuracy:  20-30%")
    print(f"  Sequence Accuracy: 0%")
    
    print("\n" + "="*70)
    print("💡 INTERPRETATION")
    print("="*70)
    
    if test_results['phoneme_accuracy'] > 0.4:
        print("\n✅ Task IS learnable with simple model!")
        print("   Problem was: complex model overfits with limited data")
        print("   Solution: Use this simple architecture")
    elif test_results['phoneme_accuracy'] > 0.3:
        print("\n~ Slight improvement, but still struggling")
        print("   Issue: 207 examples may not be enough for this task")
        print("   Need: 500-1000+ examples for reliable learning")
    else:
        print("\n❌ Even simple model can't learn well")
        print("   Core issue: Task is too hard or data too noisy")
        print("   Options:")
        print("     1. Need much more data (1000+ examples)")
        print("     2. Simplify task (use only 1-2 source languages)")
        print("     3. Add linguistic features (phonological constraints)")
    
    print("="*70)


if __name__ == "__main__":
    main()
