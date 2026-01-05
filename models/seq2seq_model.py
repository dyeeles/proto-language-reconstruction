"""
Multi-encoder attention-based decoder model for Latin reconstruction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple


class Encoder(nn.Module):
    """LSTM encoder for a single language."""
    
    def __init__(self, vocab_size: int, embed_size: int, hidden_size: int, 
                 num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_size, 
            hidden_size, 
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> Tuple[torch.Tensor, Tuple]:
        """
        Args:
            x: [batch, seq_len] input sequences
            lengths: [batch] actual lengths of sequences
            
        Returns:
            outputs: [batch, seq_len, hidden_size]
            hidden: Tuple of (h_n, c_n) final hidden states
        """
        # Embed
        embedded = self.dropout(self.embedding(x))  # [batch, seq_len, embed_size]
        
        # Pack padded sequence for efficiency
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        
        # LSTM forward
        packed_outputs, hidden = self.lstm(packed)
        
        # Unpack
        outputs, _ = nn.utils.rnn.pad_packed_sequence(
            packed_outputs, batch_first=True
        )
        
        return outputs, hidden


class MultiSourceAttention(nn.Module):
    """Attention mechanism that attends over multiple source sequences."""
    
    def __init__(self, hidden_size: int, num_sources: int):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_sources = num_sources
        
        # Attention scoring
        self.attn = nn.Linear(hidden_size * 2, hidden_size)
        self.v = nn.Linear(hidden_size, 1, bias=False)
        
    def forward(self, decoder_hidden: torch.Tensor, 
                encoder_outputs_list: List[torch.Tensor],
                encoder_masks: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            decoder_hidden: [batch, hidden_size] current decoder hidden state
            encoder_outputs_list: List of [batch, seq_len_i, hidden_size] encoder outputs
            encoder_masks: List of [batch, seq_len_i] masks (1 for valid, 0 for padding)
            
        Returns:
            context: [batch, hidden_size] weighted sum of encoder outputs
            attention_weights: [batch, num_sources, max_source_len] attention weights
        """
        batch_size = decoder_hidden.size(0)
        
        # Collect all attention weights and contexts
        all_contexts = []
        all_weights = []
        
        for enc_outputs, mask in zip(encoder_outputs_list, encoder_masks):
            # enc_outputs: [batch, seq_len, hidden_size]
            seq_len = enc_outputs.size(1)
            
            # Repeat decoder hidden for each position
            decoder_repeated = decoder_hidden.unsqueeze(1).repeat(1, seq_len, 1)
            # [batch, seq_len, hidden_size]
            
            # Concatenate and score
            energy = torch.tanh(self.attn(
                torch.cat([decoder_repeated, enc_outputs], dim=2)
            ))  # [batch, seq_len, hidden_size]
            
            scores = self.v(energy).squeeze(2)  # [batch, seq_len]
            
            # Mask padding positions
            scores = scores.masked_fill(mask == 0, -1e10)
            
            # Attention weights
            weights = F.softmax(scores, dim=1)  # [batch, seq_len]
            
            # Context vector
            context = torch.bmm(weights.unsqueeze(1), enc_outputs).squeeze(1)
            # [batch, hidden_size]
            
            all_contexts.append(context)
            all_weights.append(weights)
        
        # Combine contexts from all sources (simple average)
        combined_context = torch.stack(all_contexts, dim=1).mean(dim=1)
        # [batch, hidden_size]
        
        # Stack attention weights for visualization
        # Pad to same length for stacking
        max_len = max(w.size(1) for w in all_weights)
        padded_weights = []
        for w in all_weights:
            if w.size(1) < max_len:
                padding = torch.zeros(batch_size, max_len - w.size(1), device=w.device)
                w = torch.cat([w, padding], dim=1)
            padded_weights.append(w)
        
        attention_weights = torch.stack(padded_weights, dim=1)
        # [batch, num_sources, max_len]
        
        return combined_context, attention_weights


class AttentionDecoder(nn.Module):
    """LSTM decoder with multi-source attention."""
    
    def __init__(self, vocab_size: int, embed_size: int, hidden_size: int,
                 num_sources: int, num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        
        # LSTM input is embedding + context from attention
        self.lstm = nn.LSTM(
            embed_size + hidden_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.attention = MultiSourceAttention(hidden_size, num_sources)
        
        # Output projection
        self.out = nn.Linear(hidden_size * 2, vocab_size)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward_step(self, input_token: torch.Tensor, 
                     hidden: Tuple, 
                     encoder_outputs_list: List[torch.Tensor],
                     encoder_masks: List[torch.Tensor]) -> Tuple[torch.Tensor, Tuple, torch.Tensor]:
        """
        Single decoding step.
        
        Args:
            input_token: [batch, 1] current input token
            hidden: LSTM hidden state
            encoder_outputs_list: List of encoder outputs
            encoder_masks: List of encoder masks
            
        Returns:
            output: [batch, vocab_size] logits
            hidden: Updated LSTM hidden state
            attention_weights: Attention weights over sources
        """
        # Embed
        embedded = self.dropout(self.embedding(input_token))  # [batch, 1, embed_size]
        
        # Get attention context using previous hidden state
        h_n, c_n = hidden
        decoder_hidden = h_n[-1]  # [batch, hidden_size] (last layer)
        
        context, attention_weights = self.attention(
            decoder_hidden, encoder_outputs_list, encoder_masks
        )  # [batch, hidden_size]
        
        # Concatenate embedding and context
        lstm_input = torch.cat([embedded, context.unsqueeze(1)], dim=2)
        # [batch, 1, embed_size + hidden_size]
        
        # LSTM step
        lstm_output, hidden = self.lstm(lstm_input, hidden)
        # lstm_output: [batch, 1, hidden_size]
        
        # Output projection
        output = self.out(torch.cat([lstm_output.squeeze(1), context], dim=1))
        # [batch, vocab_size]
        
        return output, hidden, attention_weights
    
    def forward(self, target_input: torch.Tensor, 
                encoder_outputs_list: List[torch.Tensor],
                encoder_masks: List[torch.Tensor],
                encoder_hidden: Tuple,
                teacher_forcing_ratio: float = 0.5) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Full forward pass with teacher forcing.
        
        Args:
            target_input: [batch, target_len] target sequence
            encoder_outputs_list: List of encoder outputs
            encoder_masks: List of encoder masks
            encoder_hidden: Initial hidden state from encoder
            teacher_forcing_ratio: Probability of using teacher forcing
            
        Returns:
            outputs: [batch, target_len, vocab_size] logits
            attention_weights_list: List of attention weights per step
        """
        batch_size = target_input.size(0)
        target_len = target_input.size(1)
        
        # Initialize decoder hidden state with encoder hidden state
        hidden = encoder_hidden
        
        # Tensor to store outputs
        outputs = torch.zeros(batch_size, target_len, self.vocab_size, device=target_input.device)
        attention_weights_list = []
        
        # First input is SOS token
        input_token = target_input[:, 0].unsqueeze(1)  # [batch, 1]
        
        for t in range(target_len):
            # Decode one step
            output, hidden, attention_weights = self.forward_step(
                input_token, hidden, encoder_outputs_list, encoder_masks
            )
            
            outputs[:, t] = output
            attention_weights_list.append(attention_weights)
            
            # Decide whether to use teacher forcing
            use_teacher_forcing = torch.rand(1).item() < teacher_forcing_ratio
            
            if use_teacher_forcing and t < target_len - 1:
                # Use actual next token
                input_token = target_input[:, t + 1].unsqueeze(1)
            else:
                # Use predicted token
                input_token = output.argmax(dim=1).unsqueeze(1)
        
        return outputs, attention_weights_list


class LatinReconstructionModel(nn.Module):
    """Full multi-encoder attention decoder model."""
    
    def __init__(self, vocab_size: int, embed_size: int = 128, 
                 hidden_size: int = 256, num_sources: int = 4,
                 num_layers: int = 1, dropout: float = 0.1):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.num_sources = num_sources
        
        # Create separate encoder for each source language
        self.encoders = nn.ModuleList([
            Encoder(vocab_size, embed_size, hidden_size, num_layers, dropout)
            for _ in range(num_sources)
        ])
        
        self.decoder = AttentionDecoder(
            vocab_size, embed_size, hidden_size, num_sources, num_layers, dropout
        )
        
    def forward(self, source_seqs: List[torch.Tensor], 
                source_lengths: List[torch.Tensor],
                target_input: torch.Tensor,
                teacher_forcing_ratio: float = 0.5) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            source_seqs: List of [batch, seq_len] source sequences
            source_lengths: List of [batch] source lengths
            target_input: [batch, target_len] target sequence
            teacher_forcing_ratio: Probability of using teacher forcing
            
        Returns:
            outputs: [batch, target_len, vocab_size]
            attention_weights_list: Attention weights per decoding step
        """
        # Encode all source sequences
        encoder_outputs_list = []
        encoder_masks = []
        last_hidden = None
        
        for i, (encoder, source_seq, lengths) in enumerate(
            zip(self.encoders, source_seqs, source_lengths)
        ):
            outputs, hidden = encoder(source_seq, lengths)
            encoder_outputs_list.append(outputs)
            
            # Create mask for attention (1 for valid positions, 0 for padding)
            batch_size, seq_len = source_seq.size()
            mask = torch.zeros(batch_size, seq_len, device=source_seq.device)
            for b, length in enumerate(lengths):
                mask[b, :length] = 1
            encoder_masks.append(mask)
            
            # Use last encoder's hidden state to initialize decoder
            last_hidden = hidden
        
        # Decode
        outputs, attention_weights = self.decoder(
            target_input, encoder_outputs_list, encoder_masks, 
            last_hidden, teacher_forcing_ratio
        )
        
        return outputs, attention_weights


if __name__ == "__main__":
    # Test the model
    vocab_size = 100
    batch_size = 4
    num_sources = 4
    
    model = LatinReconstructionModel(
        vocab_size=vocab_size,
        embed_size=64,
        hidden_size=128,
        num_sources=num_sources
    )
    
    # Create dummy data
    source_seqs = [torch.randint(1, vocab_size, (batch_size, 10)) for _ in range(num_sources)]
    source_lengths = [torch.randint(5, 10, (batch_size,)) for _ in range(num_sources)]
    target_input = torch.randint(1, vocab_size, (batch_size, 8))
    
    # Forward pass
    outputs, attention_weights = model(source_seqs, source_lengths, target_input)
    
    print(f"Model output shape: {outputs.shape}")
    print(f"Number of attention weight tensors: {len(attention_weights)}")
    print(f"Attention weights shape: {attention_weights[0].shape}")
    print("\nModel test passed!")
