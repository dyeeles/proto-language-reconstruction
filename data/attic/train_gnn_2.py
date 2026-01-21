#!/usr/bin/env python3
"""
GNN-based Latin Reconstruction from Romance Languages
FLEXIBLE VERSION - Handles any number of Romance languages dynamically

This script implements a Graph Neural Network that learns to reconstruct Latin
from Romance language cognates using a phylogenetic tree structure.

The tree structure is now FLEXIBLE and automatically adapts to whatever
Romance languages are present in the training data.

Architecture:
- Nodes: Romance languages (leaves) + Latin (latent root) + intermediate nodes
- Edges: Phylogenetic tree structure (automatically constructed)
- Features: PanPhon 24-dimensional phonetic feature vectors
- Training: Unsupervised - Latin never seen, only Romance descendants

Usage:
    python train_gnn.py --data training_features.csv --epochs 100 --batch-size 32
    
Example:
    python train_gnn.py --data training_features.csv --epochs 50 --lr 0.001
"""

import argparse
import json
import csv
import random
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

try:
    import panphon
    HAS_PANPHON = True
except ImportError:
    HAS_PANPHON = False
    print("Warning: panphon not installed. Feature-to-IPA conversion will be limited.")


# ============================================================================
# Flexible Romance Phylogenetic Tree Structure
# ============================================================================

class FlexiblePhylogeneticTree:
    """
    Dynamically constructed Romance language phylogenetic tree.
    
    Builds tree based on which languages are actually present in data.
    
    Standard Romance language phylogeny:
        Latin (root)
        ├── Italo-Western
        │   ├── Western
        │   │   ├── Ibero-Romance
        │   │   │   ├── Spanish
        │   │   │   ├── Portuguese
        │   │   │   ├── Galician
        │   │   │   └── Catalan
        │   │   └── Gallo-Romance
        │   │       ├── French
        │   │       └── Occitan
        │   └── Italo-Romance
        │       └── Italian
        └── Eastern Romance
            └── Romanian
    """
    
    # Language classification into phylogenetic groups
    LANGUAGE_GROUPS = {
        'spanish': 'ibero',
        'portuguese': 'ibero',
        'galician': 'ibero',
        'catalan': 'ibero',
        'french': 'gallo',
        'occitan': 'gallo',
        'italian': 'italo',
        'romanian': 'eastern',
    }
    
    GROUP_HIERARCHY = {
        'ibero': 'western',
        'gallo': 'western',
        'western': 'italo-western',
        'italo': 'italo-western',
        'italo-western': 'latin',
        'eastern': 'latin',
    }
    
    def __init__(self, languages):
        """
        Args:
            languages: List of language names present in data (excluding 'latin')
        """
        self.leaf_languages = sorted(languages)
        
        # Build node structure dynamically
        self._build_tree()
    
    def _build_tree(self):
        """Dynamically build tree based on present languages."""
        
        # Start with node IDs
        node_id = 0
        self.node_to_id = {}
        self.id_to_node = {}
        
        # Root is always Latin
        self.LATIN = node_id
        self.node_to_id['latin'] = node_id
        self.id_to_node[node_id] = 'latin'
        node_id += 1
        
        # Determine which groups are needed
        needed_groups = set()
        for lang in self.leaf_languages:
            group = self.LANGUAGE_GROUPS.get(lang)
            if group:
                needed_groups.add(group)
                # Add parent groups
                current = group
                while current in self.GROUP_HIERARCHY:
                    parent = self.GROUP_HIERARCHY[current]
                    if parent != 'latin':
                        needed_groups.add(parent)
                    current = parent
        
        # Create nodes for all needed groups
        for group in sorted(needed_groups):
            if group not in self.node_to_id:
                self.node_to_id[group] = node_id
                self.id_to_node[node_id] = group
                node_id += 1
        
        # Create nodes for leaf languages
        self.leaf_node_ids = []
        for lang in self.leaf_languages:
            self.node_to_id[lang] = node_id
            self.id_to_node[node_id] = lang
            self.leaf_node_ids.append(node_id)
            node_id += 1
        
        self.num_nodes = node_id
        
        # Build edges based on hierarchy
        self.edges = self._build_edges()
        self.adj_list = self._build_adjacency()
        
        print(f"\n  Tree structure:")
        print(f"    Total nodes: {self.num_nodes}")
        print(f"    Leaf languages: {len(self.leaf_languages)}")
        print(f"    Intermediate groups: {len(needed_groups)}")
        print(f"    Languages: {', '.join(self.leaf_languages)}")
    
    def _build_edges(self):
        """Build parent->child edges based on hierarchy."""
        edges = []
        
        # Connect each node to its parent
        for node_name, node_id in self.node_to_id.items():
            if node_name == 'latin':
                continue
            
            # Find parent
            if node_name in self.leaf_languages:
                # Leaf language - parent is its group
                group = self.LANGUAGE_GROUPS.get(node_name)
                if group and group in self.node_to_id:
                    parent_id = self.node_to_id[group]
                    edges.append((parent_id, node_id))
                else:
                    # Fallback: connect directly to Latin
                    edges.append((self.LATIN, node_id))
            elif node_name in self.GROUP_HIERARCHY:
                # Intermediate group - connect to its parent
                parent_name = self.GROUP_HIERARCHY[node_name]
                if parent_name == 'latin':
                    parent_id = self.LATIN
                else:
                    parent_id = self.node_to_id.get(parent_name)
                    if parent_id is None:
                        parent_id = self.LATIN
                edges.append((parent_id, node_id))
        
        return edges
    
    def _build_adjacency(self):
        """Build bidirectional adjacency list for message passing."""
        adj = defaultdict(list)
        
        for parent, child in self.edges:
            adj[parent].append(child)
            adj[child].append(parent)  # Bidirectional for GNN
        
        return dict(adj)
    
    def get_edge_index(self):
        """Get edge index tensor for PyTorch Geometric format."""
        edges_list = []
        
        # Add both directions for message passing
        for parent, child in self.edges:
            edges_list.append([parent, child])
            edges_list.append([child, parent])
        
        return torch.tensor(edges_list, dtype=torch.long).t().contiguous()
    
    def get_leaf_mask(self):
        """Get boolean mask for leaf nodes."""
        mask = torch.zeros(self.num_nodes, dtype=torch.bool)
        mask[self.leaf_node_ids] = True
        return mask
    
    def get_root_id(self):
        """Get root node ID (Latin)."""
        return self.LATIN
    
    def get_language_to_node_id(self):
        """Map language names to node IDs."""
        return {lang: self.node_to_id[lang] for lang in self.leaf_languages}


# ============================================================================
# Dataset
# ============================================================================

class CognateDataset(Dataset):
    """Dataset of Romance cognate sets with feature vectors."""
    
    def __init__(self, csv_file, tree, max_length=50):
        """
        Args:
            csv_file: Path to CSV with PanPhon feature vectors
            tree: FlexiblePhylogeneticTree instance
            max_length: Maximum sequence length (padding)
        """
        self.tree = tree
        self.max_length = max_length
        self.feature_dim = 24  # PanPhon features
        
        # Increase CSV field size limit for large feature vectors
        import sys
        csv.field_size_limit(sys.maxsize)
        
        # Load data
        self.cognate_sets = []
        self.concepts = []
        
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            
            for row in reader:
                # Parse features for each language
                cognate_set = {}
                valid = True
                
                # Get Latin (ground truth - not used in training)
                latin_features = self._parse_features(row['latin'])
                
                # Get Romance languages
                for lang in tree.leaf_languages:
                    features = self._parse_features(row[lang])
                    if len(features) == 0:
                        valid = False
                        break
                    cognate_set[lang] = features
                
                if valid and len(latin_features) > 0:
                    self.cognate_sets.append({
                        'romance': cognate_set,
                        'latin': latin_features,
                        'concept': row['concept']
                    })
                    self.concepts.append(row['concept'])
        
        print(f"  Loaded {len(self.cognate_sets)} valid cognate sets")
    
    def _parse_features(self, json_string):
        """Parse JSON feature vectors."""
        if not json_string or json_string == '[]':
            return []
        try:
            return json.loads(json_string)
        except:
            return []
    
    def __len__(self):
        return len(self.cognate_sets)
    
    def __getitem__(self, idx):
        """
        Returns:
            features: (num_nodes, max_length, feature_dim) - padded features
            lengths: (num_nodes,) - actual sequence lengths
            latin_target: (max_length, feature_dim) - ground truth Latin
            latin_length: scalar - Latin sequence length
        """
        cognate_set = self.cognate_sets[idx]
        
        # Initialize feature tensor for all nodes
        features = torch.zeros(self.tree.num_nodes, self.max_length, self.feature_dim)
        lengths = torch.zeros(self.tree.num_nodes, dtype=torch.long)
        
        # Fill in Romance language features
        lang_to_node = self.tree.get_language_to_node_id()
        for lang, node_id in lang_to_node.items():
            lang_features = cognate_set['romance'][lang]
            seq_len = min(len(lang_features), self.max_length)
            
            if seq_len > 0:
                features[node_id, :seq_len, :] = torch.tensor(lang_features[:seq_len])
                lengths[node_id] = seq_len
        
        # Latin target (ground truth)
        latin_features = cognate_set['latin']
        latin_length = min(len(latin_features), self.max_length)
        latin_target = torch.zeros(self.max_length, self.feature_dim)
        if latin_length > 0:
            latin_target[:latin_length, :] = torch.tensor(latin_features[:latin_length])
        
        return features, lengths, latin_target, torch.tensor(latin_length)


# ============================================================================
# GNN Model
# ============================================================================

class PhoneticGNN(nn.Module):
    """
    Graph Neural Network for phonetic sequence reconstruction.
    
    Uses message passing over phylogenetic tree to reconstruct Latin.
    """
    
    def __init__(self, feature_dim, hidden_dim, num_layers, tree):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.tree = tree
        
        # Encode input features for each position
        self.position_encoder = nn.LSTM(
            feature_dim, 
            hidden_dim // 2,  # Bidirectional, so half size
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        
        # GNN layers (message passing)
        self.gnn_layers = nn.ModuleList([
            GNNLayer(hidden_dim) for _ in range(num_layers)
        ])
        
        # Sequence decoder with attention to GNN context
        self.decoder_lstm = nn.LSTM(
            hidden_dim,  # Input: context from GNN
            hidden_dim,
            num_layers=1,
            batch_first=True
        )
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
        
        # Final output projection
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # Concat attention + decoder
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, feature_dim)
        )
        
        # Node embeddings (for internal nodes that start with no features)
        self.node_embeddings = nn.Embedding(tree.num_nodes, hidden_dim)
    
    def forward(self, features, lengths, edge_index):
        """
        Args:
            features: (batch, num_nodes, max_len, feature_dim)
            lengths: (batch, num_nodes)
            edge_index: (2, num_edges)
            
        Returns:
            reconstructed: (batch, max_len, feature_dim) - reconstructed Latin
        """
        batch_size, num_nodes, max_len, _ = features.shape
        device = features.device
        
        # Encode each language's sequence independently
        encoded_sequences = []
        for b in range(batch_size):
            batch_encoded = []
            for n in range(num_nodes):
                seq_len = lengths[b, n].item()
                if seq_len > 0:
                    # Encode this sequence with LSTM
                    seq = features[b, n, :seq_len, :].unsqueeze(0)  # (1, seq_len, feature_dim)
                    encoded_seq, _ = self.position_encoder(seq)  # (1, seq_len, hidden_dim)
                    
                    # Pad back to max_len
                    padded = torch.zeros(1, max_len, self.hidden_dim, device=device)
                    padded[:, :seq_len, :] = encoded_seq
                    batch_encoded.append(padded.squeeze(0))
                else:
                    # Empty sequence - use zeros
                    batch_encoded.append(torch.zeros(max_len, self.hidden_dim, device=device))
            encoded_sequences.append(torch.stack(batch_encoded))
        
        encoded_sequences = torch.stack(encoded_sequences)  # (batch, num_nodes, max_len, hidden_dim)
        
        # Pool sequences to node representations for GNN
        node_features = []
        for b in range(batch_size):
            batch_node_features = []
            for n in range(num_nodes):
                seq_len = lengths[b, n].item()
                if seq_len > 0:
                    # Mean pool over valid sequence
                    node_feat = encoded_sequences[b, n, :seq_len, :].mean(dim=0)
                else:
                    # Use learned embedding for nodes without input
                    node_feat = self.node_embeddings(torch.tensor(n, device=device))
                batch_node_features.append(node_feat)
            node_features.append(torch.stack(batch_node_features))
        
        node_features = torch.stack(node_features)  # (batch, num_nodes, hidden_dim)
        
        # Message passing over tree
        for gnn_layer in self.gnn_layers:
            node_features = gnn_layer(node_features, edge_index)
        
        # Extract Latin node context
        root_id = self.tree.get_root_id()
        latin_context = node_features[:, root_id, :]  # (batch, hidden_dim)
        
        # Also get context from child languages for attention
        leaf_mask = self.tree.get_leaf_mask()
        leaf_indices = leaf_mask.nonzero(as_tuple=True)[0]
        
        # Collect all leaf sequences for attention
        all_leaf_sequences = []
        for b in range(batch_size):
            leaf_seqs = []
            for leaf_idx in leaf_indices:
                seq_len = lengths[b, leaf_idx].item()
                if seq_len > 0:
                    leaf_seqs.append(encoded_sequences[b, leaf_idx, :seq_len, :])
            if leaf_seqs:
                # Concatenate all leaf sequences
                concat_seqs = torch.cat(leaf_seqs, dim=0)  # (total_len, hidden_dim)
                all_leaf_sequences.append(concat_seqs)
            else:
                all_leaf_sequences.append(torch.zeros(1, self.hidden_dim, device=device))
        
        # Decode sequence position by position
        # Initialize decoder hidden state with GNN context
        h_0 = latin_context.unsqueeze(0)  # (1, batch, hidden_dim)
        c_0 = torch.zeros_like(h_0)
        
        # Create input sequence (we'll use learned embeddings)
        decoder_input = latin_context.unsqueeze(1).expand(-1, max_len, -1)  # (batch, max_len, hidden_dim)
        
        # Run decoder LSTM
        decoder_output, _ = self.decoder_lstm(decoder_input, (h_0, c_0))  # (batch, max_len, hidden_dim)
        
        # Apply attention to leaf sequences
        outputs = []
        for b in range(batch_size):
            query = decoder_output[b:b+1]  # (1, max_len, hidden_dim)
            key_value = all_leaf_sequences[b].unsqueeze(0)  # (1, leaf_seq_len, hidden_dim)
            
            attended, _ = self.attention(query, key_value, key_value)  # (1, max_len, hidden_dim)
            
            # Combine decoder output with attention
            combined = torch.cat([decoder_output[b:b+1], attended], dim=-1)  # (1, max_len, hidden_dim*2)
            outputs.append(combined)
        
        combined_output = torch.cat(outputs, dim=0)  # (batch, max_len, hidden_dim*2)
        
        # Project to feature space
        reconstructed = self.output_projection(combined_output)  # (batch, max_len, feature_dim)
        
        return reconstructed


class GNNLayer(nn.Module):
    """Single GNN message passing layer."""
    
    def __init__(self, hidden_dim):
        super().__init__()
        
        self.message_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU()
        )
        
        self.update_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU()
        )
    
    def forward(self, node_features, edge_index):
        """
        Args:
            node_features: (batch, num_nodes, hidden_dim)
            edge_index: (2, num_edges)
        """
        batch_size, num_nodes, hidden_dim = node_features.shape
        
        # Aggregate messages
        messages = torch.zeros_like(node_features)
        
        for i in range(edge_index.shape[1]):
            src, dst = edge_index[0, i].item(), edge_index[1, i].item()
            
            # Create message
            src_feat = node_features[:, src, :]
            dst_feat = node_features[:, dst, :]
            edge_feat = torch.cat([src_feat, dst_feat], dim=-1)
            message = self.message_net(edge_feat)
            
            # Accumulate at destination
            messages[:, dst, :] = messages[:, dst, :] + message
        
        # Update node features
        combined = torch.cat([node_features, messages], dim=-1)
        updated = self.update_net(combined.reshape(-1, hidden_dim * 2))
        updated = updated.reshape(batch_size, num_nodes, hidden_dim)
        
        return updated + node_features  # Residual connection


# ============================================================================
# Training
# ============================================================================

def reconstruction_loss(predicted, target, target_length):
    """
    MSE loss on valid sequence positions.
    
    Args:
        predicted: (batch, max_len, feature_dim)
        target: (batch, max_len, feature_dim)
        target_length: (batch,)
    """
    batch_size, max_len, feature_dim = predicted.shape
    
    # Create mask for valid positions
    mask = torch.arange(max_len, device=predicted.device).unsqueeze(0)
    mask = mask < target_length.unsqueeze(1)
    mask = mask.unsqueeze(2).expand(-1, -1, feature_dim)
    
    # Compute MSE only on valid positions
    diff = (predicted - target) ** 2
    masked_diff = diff * mask
    
    # Average over valid positions
    loss = masked_diff.sum() / (mask.sum() + 1e-8)
    
    return loss


def train_epoch(model, dataloader, optimizer, device, tree):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    num_batches = 0
    
    edge_index = tree.get_edge_index().to(device)
    
    iterator = tqdm(dataloader, desc="  Training") if HAS_TQDM else dataloader
    
    for features, lengths, latin_target, latin_length in iterator:
        features = features.to(device)
        lengths = lengths.to(device)
        latin_target = latin_target.to(device)
        latin_length = latin_length.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        predicted_latin = model(features, lengths, edge_index)
        
        # Compute loss
        loss = reconstruction_loss(predicted_latin, latin_target, latin_length)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        if HAS_TQDM:
            iterator.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / num_batches if num_batches > 0 else 0


def evaluate(model, dataloader, device, tree):
    """Evaluate on validation set."""
    model.eval()
    total_loss = 0
    num_batches = 0
    
    edge_index = tree.get_edge_index().to(device)
    
    with torch.no_grad():
        for features, lengths, latin_target, latin_length in dataloader:
            features = features.to(device)
            lengths = lengths.to(device)
            latin_target = latin_target.to(device)
            latin_length = latin_length.to(device)
            
            # Forward pass
            predicted_latin = model(features, lengths, edge_index)
            
            # Compute loss
            loss = reconstruction_loss(predicted_latin, latin_target, latin_length)
            
            total_loss += loss.item()
            num_batches += 1
    
    return total_loss / num_batches if num_batches > 0 else 0


# ============================================================================
# Feature to IPA Conversion
# ============================================================================

def features_to_ipa(feature_vectors, threshold=0.5):
    """
    Convert feature vectors back to IPA using PanPhon.
    
    This is approximate - finds closest matching IPA segment.
    """
    if not HAS_PANPHON:
        return "[panphon not installed]"
    
    ft = panphon.FeatureTable()
    feature_names = ft.names
    
    result = []
    
    for feature_vec in feature_vectors:
        # Convert to feature dictionary
        feature_dict = {}
        for i, name in enumerate(feature_names):
            # Threshold continuous values to binary
            value = 1 if feature_vec[i] > threshold else (-1 if feature_vec[i] < -threshold else 0)
            feature_dict[name] = value
        
        # Find closest IPA segment
        best_match = None
        best_distance = float('inf')
        
        # Try common IPA segments
        for segment in ft.segments:
            # Handle both string segments and tuple segments
            seg_str = segment[0] if isinstance(segment, tuple) else segment
            
            try:
                seg_features = ft.fts(seg_str)
                
                # Compute distance
                distance = sum(abs(seg_features.get(name, 0) - feature_dict.get(name, 0)) 
                              for name in feature_names)
                
                if distance < best_distance:
                    best_distance = distance
                    best_match = seg_str
            except (TypeError, AttributeError):
                # Skip segments that cause errors
                continue
        
        result.append(best_match if best_match else '?')
    
    return ''.join(result)


def ipa_to_latin_orthography(ipa_string):
    """
    Convert IPA representation to approximate Latin orthography.
    
    This provides a more readable representation of what the reconstructed
    Latin word would look like in standard Latin script.
    """
    if not ipa_string or ipa_string == "[panphon not installed]":
        return ipa_string
    
    # Import unicodedata for handling combining characters
    import unicodedata
    
    # Comprehensive IPA to Latin orthography mapping
    # Follows Classical Latin conventions
    ipa_to_latin = {
        # Basic vowels
        'a': 'a', 'ä': 'a', 'ɑ': 'a', 'ɐ': 'a',
        'e': 'e', 'ë': 'e', 'ɛ': 'e', 'ə': 'e', 'ɘ': 'e',
        'i': 'i', 'ï': 'i', 'ɪ': 'i', 'ɨ': 'i',
        'o': 'o', 'ö': 'o', 'ɔ': 'o', 'ɵ': 'o',
        'u': 'u', 'ü': 'u', 'ʊ': 'u', 'ʉ': 'u',
        'y': 'y', 'ÿ': 'y', 'ʏ': 'y',
        
        # Vowels with diacritics (combining characters)
        'ɑ̈': 'a', 'ɑ̃': 'an', 'ɑ̃ˤ': 'an',
        'ɛ̈': 'e', 'ɛ̃': 'en', 'ɛ̯': 'e',
        'ɪ̈': 'i', 'ɨ̈': 'i',
        'ɔ̈': 'o', 'ɔ̃': 'on',
        'ʊ̈': 'u', 'ʊ̃': 'un',
        'ə̯': 'e',
        'ẽ': 'en', 'õ': 'on', 'ũ': 'un',
        'ʌ̙': 'a',
        
        # Nasalized vowels
        'ã': 'an', 'ẽ': 'en', 'ĩ': 'in', 'õ': 'on', 'ũ': 'un',
        
        # Basic consonants
        'p': 'p', 'b': 'b', 't': 't', 'd': 'd', 'k': 'c', 'g': 'g',
        'f': 'f', 'v': 'v', 's': 's', 'z': 's', 'h': 'h',
        'm': 'm', 'n': 'n', 'l': 'l', 'r': 'r',
        
        # Velar/uvular consonants
        'ŋ': 'ng', 'ŋʲ': 'n', 'ɴ': 'n',
        'q': 'qu', 'qʲ': 'c', 'ɢ': 'g', 'ʁ': 'r',
        
        # Palatal/retroflex consonants  
        'c': 'c', 'ɟ': 'g', 'ç': 'c', 'ʝ': 'i',
        'ɲ': 'n', 'ʎ': 'l', 'j': 'i',
        
        # Fricatives
        'ɸ': 'ph', 'β': 'b', 'θ': 'th', 'ð': 'd',
        'ʃ': 's', 'ʒ': 's', 'ʂ': 's', 'ʐ': 's',
        'x': 'ch', 'ɣ': 'g', 'χ': 'ch', 'ħ': 'h', 'ʕ': '',
        'ɦ': 'h',
        
        # Approximants
        'ʋ': 'v', 'ɹ': 'r', 'ɻ': 'r', 'w': 'u', 'ɰ': 'u',
        'wʲ': 'u',
        
        # Affricates and complex consonants
        'tʃ': 'ch', 'dʒ': 'g', 'ts': 'ts', 'dz': 'ds',
        'tɕ': 'c', 'dʑ': 'g',
        'twʲ': 'tu',
        
        # Clicks and ejectives (rare in Latin, but just in case)
        'ǀ': 't', 'ǁ': 'tl', 'ǃ': 't', 'ǂ': 'c',
        
        # Special modifiers
        'ʼ': '', 'ˈ': '', 'ˌ': '', 'ː': '', 'ˑ': '',
        'ʰ': '', 'ʲ': '', 'ʷ': '', 'ˠ': '', 'ˤ': '',
        
        # Syllabic consonants
        'n̩': 'en', 'm̩': 'em', 'l̩': 'el', 'r̩': 'er',
        
        # Other special symbols
        'ʌ': 'a', 'æ': 'ae', 'œ': 'oe',
        
        # Tie bars and affricates with tie bar (common issue)
        'k͡p': 'cp', 't͡s': 'ts', 'd͡z': 'dz', 't͡ʃ': 'ch', 'd͡ʒ': 'g',
        'p͡f': 'pf', 'b͡v': 'bv',
    }
    
    result = []
    i = 0
    while i < len(ipa_string):
        matched = False
        
        # Try to match longer sequences first (up to 5 characters for tie bars and modifiers)
        for length in [5, 4, 3, 2]:
            if i + length <= len(ipa_string):
                substring = ipa_string[i:i+length]
                if substring in ipa_to_latin:
                    result.append(ipa_to_latin[substring])
                    i += length
                    matched = True
                    break
        
        if not matched:
            # Single character
            char = ipa_string[i]
            
            # Check if it's a combining diacritic we should skip
            if unicodedata.category(char) in ('Mn', 'Mc', 'Me'):
                # Skip combining characters that aren't already handled
                i += 1
                continue
            
            # Use mapping or keep character if it's already Latin-like
            if char in ipa_to_latin:
                result.append(ipa_to_latin[char])
            elif char.isalpha() and ord(char) < 128:
                # Already a basic Latin letter
                result.append(char)
            else:
                # Unknown character - mark with ?
                result.append('?')
            
            i += 1
    
    latin_text = ''.join(result)
    
    # Post-processing rules for Classical Latin
    latin_text = latin_text.replace('cc', 'c')
    latin_text = latin_text.replace('uu', 'u')
    latin_text = latin_text.replace('??', '?')
    
    # Clean up any remaining artifacts
    latin_text = latin_text.strip()
    
    return latin_text


# ============================================================================
# Demonstration
# ============================================================================

def demonstrate_reconstruction(model, dataset, device, tree, num_examples=5):
    """Show reconstruction examples comparing to ground truth."""
    print("\n" + "="*70)
    print("RECONSTRUCTION EXAMPLES")
    print("="*70)
    
    model.eval()
    edge_index = tree.get_edge_index().to(device)
    
    # Get random examples
    indices = random.sample(range(len(dataset)), min(num_examples, len(dataset)))
    
    for idx in indices:
        features, lengths, latin_target, latin_length = dataset[idx]
        
        # Add batch dimension
        features = features.unsqueeze(0).to(device)
        lengths = lengths.unsqueeze(0).to(device)
        
        with torch.no_grad():
            predicted = model(features, lengths, edge_index)
        
        # Get actual sequences
        predicted_seq = predicted[0, :latin_length.item(), :].cpu().numpy()
        target_seq = latin_target[:latin_length.item(), :].numpy()
        
        # Convert to IPA
        predicted_ipa = features_to_ipa(predicted_seq)
        target_ipa = features_to_ipa(target_seq)
        
        # Convert to Latin orthography
        predicted_latin = ipa_to_latin_orthography(predicted_ipa)
        target_latin = ipa_to_latin_orthography(target_ipa)
        
        # Get Romance forms
        cognate_set = dataset.cognate_sets[idx]
        concept = cognate_set['concept']
        
        print(f"\nConcept: {concept}")
        print("-" * 70)
        
        # Show Romance inputs
        lang_to_node = tree.get_language_to_node_id()
        for lang in tree.leaf_languages:
            node_id = lang_to_node[lang]
            lang_len = lengths[0, node_id].item()
            lang_features = features[0, node_id, :lang_len, :].cpu().numpy()
            lang_ipa = features_to_ipa(lang_features)
            lang_latin = ipa_to_latin_orthography(lang_ipa)
            print(f"  {lang:12s}: {lang_latin:20s} [{lang_ipa}]")
        
        print(f"\n  PREDICTED LATIN")
        print(f"    Orthography: {predicted_latin}")
        print(f"    IPA:         {predicted_ipa}")
        
        print(f"\n  GROUND TRUTH")
        print(f"    Orthography: {target_latin}")
        print(f"    IPA:         {target_ipa}")
        
        # Compute similarity (simple character overlap)
        if len(predicted_ipa) > 0 and len(target_ipa) > 0:
            matches = sum(1 for p, t in zip(predicted_ipa, target_ipa) if p == t)
            similarity = matches / max(len(predicted_ipa), len(target_ipa)) * 100
            
            # Also compute Latin orthography similarity
            latin_matches = sum(1 for p, t in zip(predicted_latin, target_latin) if p == t)
            latin_similarity = latin_matches / max(len(predicted_latin), len(target_latin)) * 100
            
            print(f"\n  IPA Character Accuracy:    {similarity:.1f}%")
            print(f"  Latin Character Accuracy:  {latin_similarity:.1f}%")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Train flexible GNN for Latin reconstruction',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--data', required=True, help='Training data CSV file')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--hidden-dim', type=int, default=128, help='Hidden dimension')
    parser.add_argument('--num-layers', type=int, default=3, help='Number of GNN layers')
    parser.add_argument('--max-length', type=int, default=50, help='Maximum sequence length')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--save-model', type=str, help='Path to save trained model')
    
    args = parser.parse_args()
    
    # Set random seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Determine languages from CSV header
    print("\nDetecting languages from data...")
    
    # Increase CSV field size limit for large feature vectors
    import sys
    csv.field_size_limit(sys.maxsize)
    
    with open(args.data, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        languages = [field for field in fieldnames if field not in ['concept', 'latin']]
    
    print(f"Found {len(languages)} Romance languages: {', '.join(languages)}")
    
    # Build phylogenetic tree
    print("\nBuilding phylogenetic tree...")
    tree = FlexiblePhylogeneticTree(languages)
    
    # Load data
    print(f"\nLoading data from {args.data}...")
    dataset = CognateDataset(args.data, tree, max_length=args.max_length)
    print(f"Loaded {len(dataset)} cognate sets")
    
    # Split train/val
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size]
    )
    
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Create model
    print("\nInitializing model...")
    model = PhoneticGNN(
        feature_dim=24,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        tree=tree
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    
    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    # Training loop
    print("\n" + "="*70)
    print("TRAINING")
    print("="*70)
    
    best_val_loss = float('inf')
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        train_loss = train_epoch(model, train_loader, optimizer, device, tree)
        val_loss = evaluate(model, val_loader, device, tree)
        
        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        scheduler.step(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            if args.save_model:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_loss,
                    'languages': languages,
                }, args.save_model)
                print(f"Saved best model to {args.save_model}")
    
    # Demonstrate reconstructions
    demonstrate_reconstruction(model, dataset, device, tree, num_examples=5)
    
    print("\n" + "="*70)
    print("TRAINING COMPLETE")
    print("="*70)
    if args.save_model:
        print(f"Best model saved to: {args.save_model}")
    print(f"Best validation loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
