"""
PyTorch Dataset for Latin reconstruction task.
"""

import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from typing import Dict, List, Tuple
import numpy as np


class LatinReconstructionDataset(Dataset):
    """Dataset for multi-source Latin reconstruction."""
    
    def __init__(self, data: Dict, vocab, language_order: List[str] = None):
        """
        Args:
            data: Dictionary from load_and_process_data
            vocab: PhonemeVocab instance
            language_order: Order of source languages (default: alphabetical)
        """
        self.concepts = data['concepts']
        self.source_phonemes = data['source_phonemes']
        self.target_phonemes = data['target_phonemes']
        self.vocab = vocab
        
        if language_order is None:
            self.language_order = sorted(data['source_languages'])
        else:
            self.language_order = language_order
        
        self.num_languages = len(self.language_order)
        
    def __len__(self) -> int:
        return len(self.concepts)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Returns:
            Dictionary with:
                - source_seqs: List of encoded source sequences (one per language)
                - target_seq: Encoded target sequence
                - concept: The concept string
        """
        # Encode source sequences for each language
        source_seqs = []
        for lang in self.language_order:
            phonemes = self.source_phonemes[idx][lang]
            encoded = self.vocab.encode(phonemes, add_eos=True)
            source_seqs.append(torch.tensor(encoded, dtype=torch.long))
        
        # Encode target sequence
        target_phonemes = self.target_phonemes[idx]
        # For target, we need both input (with SOS) and output (with EOS)
        target_input = [self.vocab.phoneme2idx['<SOS>']] + \
                       self.vocab.encode(target_phonemes, add_eos=False)
        target_output = self.vocab.encode(target_phonemes, add_eos=True)
        
        return {
            'source_seqs': source_seqs,  # List of tensors
            'target_input': torch.tensor(target_input, dtype=torch.long),
            'target_output': torch.tensor(target_output, dtype=torch.long),
            'concept': self.concepts[idx]
        }


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function to handle variable-length sequences.
    Pads sequences in a batch to the same length.
    """
    # Get number of languages from first item
    num_languages = len(batch[0]['source_seqs'])
    
    # Separate source sequences by language
    source_by_lang = [[] for _ in range(num_languages)]
    for item in batch:
        for lang_idx, seq in enumerate(item['source_seqs']):
            source_by_lang[lang_idx].append(seq)
    
    # Pad each language's sequences
    padded_sources = []
    source_lengths = []
    for lang_seqs in source_by_lang:
        padded = pad_sequence(lang_seqs, batch_first=True, padding_value=0)
        lengths = torch.tensor([len(seq) for seq in lang_seqs])
        padded_sources.append(padded)
        source_lengths.append(lengths)
    
    # Pad target sequences
    target_inputs = [item['target_input'] for item in batch]
    target_outputs = [item['target_output'] for item in batch]
    
    padded_target_input = pad_sequence(target_inputs, batch_first=True, padding_value=0)
    padded_target_output = pad_sequence(target_outputs, batch_first=True, padding_value=0)
    target_lengths = torch.tensor([len(seq) for seq in target_outputs])
    
    concepts = [item['concept'] for item in batch]
    
    return {
        'source_seqs': padded_sources,      # List of [batch, seq_len] tensors
        'source_lengths': source_lengths,    # List of [batch] tensors
        'target_input': padded_target_input, # [batch, seq_len]
        'target_output': padded_target_output, # [batch, seq_len]
        'target_lengths': target_lengths,    # [batch]
        'concepts': concepts
    }


def create_dataloaders(data: Dict, vocab, batch_size: int = 8, 
                       train_split: float = 0.7, val_split: float = 0.15,
                       seed: int = 42):
    """
    Create train/val/test dataloaders with stratified split.
    
    Args:
        data: Dictionary from load_and_process_data
        vocab: PhonemeVocab instance
        batch_size: Batch size for training
        train_split: Proportion for training
        val_split: Proportion for validation
        seed: Random seed for reproducibility
    
    Returns:
        train_loader, val_loader, test_loader
    """
    from torch.utils.data import DataLoader, Subset
    
    # Set random seed
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Create full dataset
    full_dataset = LatinReconstructionDataset(data, vocab)
    
    # Create indices and shuffle
    n_samples = len(full_dataset)
    indices = np.arange(n_samples)
    np.random.shuffle(indices)
    
    # Split indices
    train_size = int(train_split * n_samples)
    val_size = int(val_split * n_samples)
    
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]
    
    print(f"\nDataset split:")
    print(f"  Training:   {len(train_indices)} samples")
    print(f"  Validation: {len(val_indices)} samples")
    print(f"  Test:       {len(test_indices)} samples")
    
    # Create subset datasets
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)
    test_dataset = Subset(full_dataset, test_indices)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test the dataset
    from phoneme_utils import load_and_process_data, PhonemeVocab
    
    data = load_and_process_data('../data/swadesh_ipa.csv')
    
    # Build vocabulary
    all_phonemes = []
    for source_dict in data['source_phonemes']:
        for phonemes in source_dict.values():
            all_phonemes.append(phonemes)
    all_phonemes.extend(data['target_phonemes'])
    
    vocab = PhonemeVocab()
    vocab.build_vocab(all_phonemes)
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        data, vocab, batch_size=4
    )
    
    # Test batch
    print("\n" + "="*60)
    print("Testing dataloader batch:")
    print("="*60)
    batch = next(iter(train_loader))
    
    print(f"\nBatch structure:")
    print(f"  Number of source languages: {len(batch['source_seqs'])}")
    print(f"  Source sequence shapes: {[s.shape for s in batch['source_seqs']]}")
    print(f"  Target input shape: {batch['target_input'].shape}")
    print(f"  Target output shape: {batch['target_output'].shape}")
    print(f"  Concepts: {batch['concepts']}")
    
    print(f"\nFirst sample in batch:")
    print(f"  Concept: {batch['concepts'][0]}")
    for i, lang in enumerate(data['source_languages']):
        seq = batch['source_seqs'][i][0]
        seq_len = batch['source_lengths'][i][0]
        phonemes = vocab.decode(seq[:seq_len].tolist())
        print(f"  {lang:12s}: {' '.join(phonemes)}")
    
    target = batch['target_output'][0]
    target_len = batch['target_lengths'][0]
    target_phonemes = vocab.decode(target[:target_len].tolist())
    print(f"  {'latin':12s}: {' '.join(target_phonemes)}")
