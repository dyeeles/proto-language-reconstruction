#!/usr/bin/env python3
"""
UNSUPERVISED GNN-based Latin Reconstruction from Romance Languages

This script implements a truly UNSUPERVISED Graph Neural Network that learns 
to reconstruct Latin from Romance language cognates WITHOUT ever seeing Latin 
during training.

KEY DIFFERENCE FROM SUPERVISED VERSION:
- Supervised: Compares predicted Latin → ground truth Latin (uses Latin labels)
- Unsupervised: Compares predicted Romance → observed Romance (learns Latin as latent variable)

Training objective:
1. Infer a latent Latin representation at the root node
2. Use that representation to predict all descendant Romance languages
3. Minimize error between predicted and observed Romance languages
4. Latin ground truth is ONLY used for final validation

Architecture:
- Bottom-up: Romance leaves → Latin root (inference)
- Top-down: Latin root → Romance leaves (reconstruction)
- Loss: How well can inferred Latin explain observed Romance forms?

Usage:
    python train_gnn_unsupervised.py --data training_features.csv --epochs 100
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
        self._build_tree()
    
    def _build_tree(self):
        """Dynamically build tree based on present languages."""
        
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
        
        for node_name, node_id in self.node_to_id.items():
            if node_name == 'latin':
                continue
            
            # Find parent
            if node_name in self.leaf_languages:
                group = self.LANGUAGE_GROUPS.get(node_name)
                if group and group in self.node_to_id:
                    parent_id = self.node_to_id[group]
                    edges.append((parent_id, node_id))
                else:
                    edges.append((self.LATIN, node_id))
            elif node_name in self.GROUP_HIERARCHY:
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
            adj[child].append(parent)
        
        return dict(adj)
    
    def get_edge_index(self):
        """Get edge index tensor for PyTorch Geometric format."""
        edges_list = []
        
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
        
        # Increase CSV field size limit
        import sys
        csv.field_size_limit(sys.maxsize)
        
        # Load data
        self.cognate_sets = []
        self.concepts = []
        self.english_glosses = []
        
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            
            for row in reader:
                cognate_set = {}
                valid = True
                
                # Get Latin (ground truth - stored but NOT used in training)
                latin_features = self._parse_features(row['latin'])
                
                # Get Romance languages
                for lang in tree.leaf_languages:
                    features = self._parse_features(row[lang])
                    if len(features) == 0:
                        valid = False
                        break
                    cognate_set[lang] = features
                
                if valid and len(latin_features) > 0:
                    english = row.get('english', row['concept']).strip()
                    if not english:
                        english = row['concept']
                    
                    self.cognate_sets.append({
                        'romance': cognate_set,
                        'latin': latin_features,  # Stored for validation only
                        'concept': row['concept'],
                        'english': english
                    })
                    self.concepts.append(row['concept'])
                    self.english_glosses.append(english)
        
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
            latin_target: (max_length, feature_dim) - ground truth Latin (for validation)
            latin_length: scalar - Latin sequence length (for validation)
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
        
        # Latin target (stored for validation, not used in training loss)
        latin_features = cognate_set['latin']
        latin_length = min(len(latin_features), self.max_length)
        latin_target = torch.zeros(self.max_length, self.feature_dim)
        if latin_length > 0:
            latin_target[:latin_length, :] = torch.tensor(latin_features[:latin_length])
        
        return features, lengths, latin_target, torch.tensor(latin_length)


# ============================================================================
# UNSUPERVISED GNN Model
# ============================================================================

class UnsupervisedPhoneticGNN(nn.Module):
    """
    UNSUPERVISED Graph Neural Network for phonetic reconstruction.
    
    Architecture:
    1. Bottom-up: Encode Romance languages → infer latent Latin at root
    2. Top-down: Decode Latin → reconstruct Romance languages
    3. Loss: Reconstruction error on Romance languages (NOT Latin!)
    
    Latin is never seen during training - it's a latent variable.
    """
    
    def __init__(self, feature_dim, hidden_dim, num_layers, tree):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.tree = tree
        
        # === BOTTOM-UP: Encode observed Romance → infer Latin ===
        
        # Encode input features for each leaf language
        self.encoder_lstm = nn.LSTM(
            feature_dim, 
            hidden_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )
        
        # Bottom-up GNN layers (aggregate children → parents)
        self.bottom_up_gnn = nn.ModuleList([
            GNNLayer(hidden_dim) for _ in range(num_layers)
        ])
        
        # Node embeddings for nodes without input features
        self.node_embeddings = nn.Embedding(tree.num_nodes, hidden_dim)
        
        # === TOP-DOWN: Decode Latin → reconstruct Romance ===
        
        # Top-down GNN layers (propagate Latin → descendants)
        self.top_down_gnn = nn.ModuleList([
            GNNLayer(hidden_dim) for _ in range(num_layers)
        ])
        
        # Decoder for each language
        self.decoder_lstm = nn.LSTM(
            hidden_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True
        )
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
        
        # Output projection
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, feature_dim)
        )
    
    def forward(self, features, lengths, edge_index):
        """
        Args:
            features: (batch, num_nodes, max_len, feature_dim)
            lengths: (batch, num_nodes)
            edge_index: (2, num_edges)
            
        Returns:
            reconstructed_romance: (batch, num_nodes, max_len, feature_dim)
            latent_latin: (batch, max_len, feature_dim) - for inspection
        """
        batch_size, num_nodes, max_len, _ = features.shape
        device = features.device
        
        # === STEP 1: BOTTOM-UP - Infer Latin from Romance ===
        
        # Encode each Romance language's sequence
        encoded_sequences = []
        for b in range(batch_size):
            batch_encoded = []
            for n in range(num_nodes):
                seq_len = lengths[b, n].item()
                if seq_len > 0:
                    seq = features[b, n, :seq_len, :].unsqueeze(0)
                    encoded_seq, _ = self.encoder_lstm(seq)
                    
                    padded = torch.zeros(1, max_len, self.hidden_dim, device=device)
                    padded[:, :seq_len, :] = encoded_seq
                    batch_encoded.append(padded.squeeze(0))
                else:
                    batch_encoded.append(torch.zeros(max_len, self.hidden_dim, device=device))
            encoded_sequences.append(torch.stack(batch_encoded))
        
        encoded_sequences = torch.stack(encoded_sequences)
        
        # Pool to node representations
        node_features = []
        for b in range(batch_size):
            batch_node_features = []
            for n in range(num_nodes):
                seq_len = lengths[b, n].item()
                if seq_len > 0:
                    node_feat = encoded_sequences[b, n, :seq_len, :].mean(dim=0)
                else:
                    node_feat = self.node_embeddings(torch.tensor(n, device=device))
                batch_node_features.append(node_feat)
            node_features.append(torch.stack(batch_node_features))
        
        node_features = torch.stack(node_features)
        
        # Bottom-up message passing (children → parents → Latin root)
        for gnn_layer in self.bottom_up_gnn:
            node_features = gnn_layer(node_features, edge_index)
        
        # Extract inferred Latin representation
        root_id = self.tree.get_root_id()
        latin_context = node_features[:, root_id, :]  # (batch, hidden_dim)
        
        # === STEP 2: TOP-DOWN - Reconstruct Romance from Latin ===
        
        # Propagate Latin down the tree
        propagated_features = node_features.clone()
        for gnn_layer in self.top_down_gnn:
            propagated_features = gnn_layer(propagated_features, edge_index)
        
        # Reconstruct each Romance language
        reconstructed_all = []
        
        leaf_mask = self.tree.get_leaf_mask()
        
        for n in range(num_nodes):
            # Get context for this node from top-down propagation
            node_context = propagated_features[:, n, :]  # (batch, hidden_dim)
            
            # Decode sequence
            h_0 = node_context.unsqueeze(0)
            c_0 = torch.zeros_like(h_0)
            
            decoder_input = node_context.unsqueeze(1).expand(-1, max_len, -1)
            decoder_output, _ = self.decoder_lstm(decoder_input, (h_0, c_0))
            
            # Self-attention
            attended, _ = self.attention(decoder_output, decoder_output, decoder_output)
            
            # Combine and project
            combined = torch.cat([decoder_output, attended], dim=-1)
            reconstructed_seq = self.output_projection(combined)
            
            reconstructed_all.append(reconstructed_seq)
        
        reconstructed_romance = torch.stack(reconstructed_all, dim=1)
        
        # Also decode Latin for inspection (not used in loss!)
        h_0 = latin_context.unsqueeze(0)
        c_0 = torch.zeros_like(h_0)
        decoder_input = latin_context.unsqueeze(1).expand(-1, max_len, -1)
        decoder_output, _ = self.decoder_lstm(decoder_input, (h_0, c_0))
        attended, _ = self.attention(decoder_output, decoder_output, decoder_output)
        combined = torch.cat([decoder_output, attended], dim=-1)
        latent_latin = self.output_projection(combined)
        
        return reconstructed_romance, latent_latin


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
        
        messages = torch.zeros_like(node_features)
        
        for i in range(edge_index.shape[1]):
            src, dst = edge_index[0, i].item(), edge_index[1, i].item()
            
            src_feat = node_features[:, src, :]
            dst_feat = node_features[:, dst, :]
            edge_feat = torch.cat([src_feat, dst_feat], dim=-1)
            message = self.message_net(edge_feat)
            
            messages[:, dst, :] = messages[:, dst, :] + message
        
        combined = torch.cat([node_features, messages], dim=-1)
        updated = self.update_net(combined.reshape(-1, hidden_dim * 2))
        updated = updated.reshape(batch_size, num_nodes, hidden_dim)
        
        return updated + node_features


# ============================================================================
# UNSUPERVISED Training
# ============================================================================

def unsupervised_reconstruction_loss(predicted_romance, observed_romance, lengths, tree):
    """
    UNSUPERVISED LOSS: Compare predicted Romance to observed Romance.
    
    This is the KEY difference from supervised learning!
    
    Args:
        predicted_romance: (batch, num_nodes, max_len, feature_dim)
        observed_romance: (batch, num_nodes, max_len, feature_dim)
        lengths: (batch, num_nodes)
        tree: Phylogenetic tree
    
    Returns:
        loss: MSE on leaf (Romance) languages only
    """
    batch_size, num_nodes, max_len, feature_dim = predicted_romance.shape
    device = predicted_romance.device
    
    # Only compute loss on LEAF nodes (Romance languages)
    leaf_mask = tree.get_leaf_mask().to(device)
    
    total_loss = 0
    total_count = 0
    
    for b in range(batch_size):
        for n in range(num_nodes):
            if not leaf_mask[n]:
                continue  # Skip non-leaf nodes
            
            seq_len = lengths[b, n].item()
            if seq_len == 0:
                continue
            
            # MSE on valid positions for this language
            pred = predicted_romance[b, n, :seq_len, :]
            obs = observed_romance[b, n, :seq_len, :]
            
            loss = F.mse_loss(pred, obs)
            total_loss += loss
            total_count += 1
    
    return total_loss / (total_count + 1e-8)


def supervised_validation_loss(predicted_latin, target_latin, target_length):
    """
    VALIDATION ONLY: Compare predicted Latin to ground truth.
    
    This is used ONLY for validation - never for training!
    """
    batch_size, max_len, feature_dim = predicted_latin.shape
    
    mask = torch.arange(max_len, device=predicted_latin.device).unsqueeze(0)
    mask = mask < target_length.unsqueeze(1)
    mask = mask.unsqueeze(2).expand(-1, -1, feature_dim)
    
    diff = (predicted_latin - target_latin) ** 2
    masked_diff = diff * mask
    
    loss = masked_diff.sum() / (mask.sum() + 1e-8)
    
    return loss


def train_epoch(model, dataloader, optimizer, device, tree):
    """Train for one epoch using UNSUPERVISED loss."""
    model.train()
    total_recon_loss = 0
    total_latin_val_loss = 0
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
        reconstructed_romance, latent_latin = model(features, lengths, edge_index)
        
        # UNSUPERVISED LOSS: Reconstruct Romance from inferred Latin
        # This is what actually trains the model!
        recon_loss = unsupervised_reconstruction_loss(
            reconstructed_romance, features, lengths, tree
        )
        
        # Supervised validation loss (NOT used for backprop, just monitoring)
        with torch.no_grad():
            latin_val_loss = supervised_validation_loss(
                latent_latin, latin_target, latin_length
            )
        
        # CRITICAL: Backpropagate ONLY the unsupervised loss
        recon_loss.backward()
        optimizer.step()
        
        total_recon_loss += recon_loss.item()
        total_latin_val_loss += latin_val_loss.item()
        num_batches += 1
        
        if HAS_TQDM:
            iterator.set_postfix({
                'recon': f'{recon_loss.item():.4f}',
                'latin_val': f'{latin_val_loss.item():.4f}'
            })
    
    avg_recon = total_recon_loss / num_batches if num_batches > 0 else 0
    avg_latin = total_latin_val_loss / num_batches if num_batches > 0 else 0
    
    return avg_recon, avg_latin


def evaluate(model, dataloader, device, tree):
    """Evaluate on validation set."""
    if dataloader is None:
        return 0.0, 0.0
    
    model.eval()
    total_recon_loss = 0
    total_latin_val_loss = 0
    num_batches = 0
    
    edge_index = tree.get_edge_index().to(device)
    
    with torch.no_grad():
        for features, lengths, latin_target, latin_length in dataloader:
            features = features.to(device)
            lengths = lengths.to(device)
            latin_target = latin_target.to(device)
            latin_length = latin_length.to(device)
            
            reconstructed_romance, latent_latin = model(features, lengths, edge_index)
            
            # Unsupervised loss
            recon_loss = unsupervised_reconstruction_loss(
                reconstructed_romance, features, lengths, tree
            )
            
            # Validation loss (how well did we reconstruct Latin?)
            latin_val_loss = supervised_validation_loss(
                latent_latin, latin_target, latin_length
            )
            
            total_recon_loss += recon_loss.item()
            total_latin_val_loss += latin_val_loss.item()
            num_batches += 1
    
    avg_recon = total_recon_loss / num_batches if num_batches > 0 else 0
    avg_latin = total_latin_val_loss / num_batches if num_batches > 0 else 0
    
    return avg_recon, avg_latin


# ============================================================================
# Feature to IPA Conversion
# ============================================================================

def features_to_ipa(feature_vectors, threshold=0.5):
    """Convert feature vectors back to IPA using PanPhon."""
    if not HAS_PANPHON:
        return "[panphon not installed]"
    
    ft = panphon.FeatureTable()
    feature_names = ft.names
    
    result = []
    
    for feature_vec in feature_vectors:
        feature_dict = {}
        for i, name in enumerate(feature_names):
            value = 1 if feature_vec[i] > threshold else (-1 if feature_vec[i] < -threshold else 0)
            feature_dict[name] = value
        
        best_match = None
        best_distance = float('inf')
        
        for segment in ft.segments:
            seg_str = segment[0] if isinstance(segment, tuple) else segment
            
            try:
                seg_features = ft.fts(seg_str)
                distance = sum(abs(seg_features.get(name, 0) - feature_dict.get(name, 0)) 
                              for name in feature_names)
                
                if distance < best_distance:
                    best_distance = distance
                    best_match = seg_str
            except (TypeError, AttributeError):
                continue
        
        result.append(best_match if best_match else '?')
    
    return ''.join(result)


def ipa_to_english_pronunciation(ipa_text):
    """Convert IPA to approximate English pronunciation."""
    # Simplified conversion (same as before)
    mapping = {
        'p': 'p', 'b': 'b', 't': 't', 'd': 'd', 'k': 'k', 'g': 'g',
        'f': 'f', 'v': 'v', 's': 's', 'z': 'z', 'ʃ': 'sh', 'ʒ': 'zh',
        'h': 'h', 'm': 'm', 'n': 'n', 'ŋ': 'ng', 'l': 'l', 'r': 'r',
        'w': 'w', 'j': 'y',
        'i': 'ee', 'e': 'eh', 'ɛ': 'eh', 'a': 'ah', 'ɑ': 'ah', 
        'o': 'oh', 'u': 'oo', 'ə': 'uh',
        'ː': '',  # Length marker
        'ˈ': '',  # Stress marker
        'ˌ': '',  # Secondary stress
        '.': '',  # Syllable break
    }
    
    result = []
    i = 0
    while i < len(ipa_text):
        char = ipa_text[i]
        if char in mapping:
            result.append(mapping[char])
        elif char.isalpha() and ord(char) < 128:
            result.append(char)
        else:
            result.append('?')
        i += 1
    
    return ''.join(result).strip()


# ============================================================================
# Demonstration
# ============================================================================

def demonstrate_reconstruction(model, dataset, device, tree, num_examples=5):
    """Show reconstruction examples comparing to ground truth."""
    print("\n" + "="*70)
    print("UNSUPERVISED RECONSTRUCTION EXAMPLES")
    print("="*70)
    print("Note: Latin was NEVER seen during training!")
    print("="*70)
    
    model.eval()
    edge_index = tree.get_edge_index().to(device)
    
    indices = random.sample(range(len(dataset)), min(num_examples, len(dataset)))
    
    for idx in indices:
        features, lengths, latin_target, latin_length = dataset[idx]
        
        features = features.unsqueeze(0).to(device)
        lengths = lengths.unsqueeze(0).to(device)
        
        with torch.no_grad():
            _, latent_latin = model(features, lengths, edge_index)
        
        predicted_seq = latent_latin[0, :latin_length.item(), :].cpu().numpy()
        target_seq = latin_target[:latin_length.item(), :].numpy()
        
        predicted_ipa = features_to_ipa(predicted_seq)
        target_ipa = features_to_ipa(target_seq)
        
        predicted_eng = ipa_to_english_pronunciation(predicted_ipa)
        target_eng = ipa_to_english_pronunciation(target_ipa)
        
        cognate_set = dataset.cognate_sets[idx]
        english_gloss = cognate_set['english']
        concept_id = cognate_set['concept']
        
        print(f"\nConcept: {english_gloss}")
        if english_gloss != concept_id:
            print(f"         (ID: {concept_id})")
        print("-" * 70)
        
        # Show Romance inputs
        lang_to_node = tree.get_language_to_node_id()
        for lang in tree.leaf_languages:
            node_id = lang_to_node[lang]
            lang_len = lengths[0, node_id].item()
            lang_features = features[0, node_id, :lang_len, :].cpu().numpy()
            lang_ipa = features_to_ipa(lang_features)
            lang_eng = ipa_to_english_pronunciation(lang_ipa)
            print(f"  {lang:12s}: {lang_eng:30s} [{lang_ipa}]")
        
        print(f"\n  UNSUPERVISED RECONSTRUCTION")
        print(f"    Pronunciation: {predicted_eng}")
        print(f"    IPA:           {predicted_ipa}")
        
        print(f"\n  GROUND TRUTH (never seen!)")
        print(f"    Pronunciation: {target_eng}")
        print(f"    IPA:           {target_ipa}")
        
        if len(predicted_ipa) > 0 and len(target_ipa) > 0:
            matches = sum(1 for p, t in zip(predicted_ipa, target_ipa) if p == t)
            similarity = matches / max(len(predicted_ipa), len(target_ipa)) * 100
            
            eng_matches = sum(1 for p, t in zip(predicted_eng, target_eng) if p == t)
            eng_similarity = eng_matches / max(len(predicted_eng), len(target_eng)) * 100 if max(len(predicted_eng), len(target_eng)) > 0 else 0
            
            print(f"\n  IPA Character Accuracy:            {similarity:.1f}%")
            print(f"  Pronunciation Character Accuracy:  {eng_similarity:.1f}%")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Train UNSUPERVISED GNN for Latin reconstruction',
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
    parser.add_argument('--save-model', type=str, default='latin_gnn_unsupervised.pt', help='Path to save model')
    
    args = parser.parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    print("\nDetecting languages from data...")
    
    import sys
    csv.field_size_limit(sys.maxsize)
    
    with open(args.data, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        languages = [field for field in fieldnames if field not in ['concept', 'latin', 'english']]
    
    print(f"Found {len(languages)} Romance languages: {', '.join(languages)}")
    
    print("\nBuilding phylogenetic tree...")
    tree = FlexiblePhylogeneticTree(languages)
    
    print(f"\nLoading data from {args.data}...")
    dataset = CognateDataset(args.data, tree, max_length=args.max_length)
    print(f"Loaded {len(dataset)} cognate sets")
    
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = None

    
    print("\nInitializing UNSUPERVISED model...")
    model = UnsupervisedPhoneticGNN(
        feature_dim=24,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        tree=tree
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    print("\n" + "="*70)
    print("UNSUPERVISED TRAINING")
    print("="*70)
    print("Training objective: Reconstruct Romance from latent Latin")
    print("Latin ground truth is NEVER used for backpropagation!")
    print("="*70)
    
    best_val_recon_loss = float('inf')
    best_val_latin_loss = float('inf')
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        train_recon, train_latin = train_epoch(model, train_loader, optimizer, device, tree)
        val_recon, val_latin = evaluate(model, val_loader, device, tree)
        
        print(f"Train - Recon Loss: {train_recon:.4f}, Latin Val: {train_latin:.4f}")
        if val_loader is not None:
            print(f"Val   - Recon Loss: {val_recon:.4f}, Latin Val: {val_latin:.4f}")
        
        # Use training loss for scheduler if no validation set
        scheduler_loss = val_recon if val_loader is not None else train_recon
        scheduler.step(scheduler_loss)
        
        # Save best model based on appropriate metric
        save_loss = val_recon if val_loader is not None else train_recon
        if save_loss < best_val_recon_loss:
            best_val_recon_loss = save_loss
            best_val_latin_loss = val_latin if val_loader is not None else train_latin
            if args.save_model:
                save_data = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'recon_loss': best_val_recon_loss,
                    'latin_loss': best_val_latin_loss,
                    'languages': languages,
                }
                torch.save(save_data, args.save_model)
                print(f"Saved best model (by recon loss) to {args.save_model}")
    
    demonstrate_reconstruction(model, dataset, device, tree, num_examples=5)
    
    print("\n" + "="*70)
    print("UNSUPERVISED TRAINING COMPLETE")
    print("="*70)
    if args.save_model:
        print(f"Best model saved to: {args.save_model}")
    metric_name = "validation" if val_loader is not None else "training"
    print(f"Best {metric_name} reconstruction loss: {best_val_recon_loss:.4f}")
    print(f"Best {metric_name} Latin accuracy: {best_val_latin_loss:.4f}")
    print("\nNote: 'Latin accuracy' is for validation only - Latin was NEVER")
    print("      used during training! The model learned it as a latent variable.")


if __name__ == "__main__":
    main()
