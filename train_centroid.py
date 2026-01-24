#!/usr/bin/env python3
"""
CENTROID-BASED PROTO-LANGUAGE RECONSTRUCTION

Compares multiple approaches for computing proto-form from descendants:
1. Position-by-position centroid (simple averaging)
2. DTW-aligned sequence averaging
3. Sequence embedding averaging (autoencoder-style)
4. Continuous path averaging (trajectory-based)

All methods produce a DETERMINISTIC proto-form baseline.
Then a decoder learns to predict descendants from the proto-form.

NO learned proto-embeddings - proto is purely computed from descendants!

Usage:
    python train_centroid_baseline.py \\
        --data features.csv \\
        --centroid-method position  # or dtw, embedding, path
"""

import argparse
import json
import csv
import random
import math
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from scipy.interpolate import interp1d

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
# Phylogenetic Tree
# ============================================================================

class FlexiblePhylogeneticTree:
    """Dynamically constructed phylogenetic tree."""
    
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
        'italo-western': 'proto',
        'eastern': 'proto',
    }
    
    def __init__(self, languages, proto_name='proto'):
        self.leaf_languages = sorted(languages)
        self.proto_name = proto_name
        self._build_tree()
    
    def _build_tree(self):
        node_id = 0
        self.node_to_id = {}
        self.id_to_node = {}
        
        self.PROTO = node_id
        self.node_to_id[self.proto_name] = node_id
        self.id_to_node[node_id] = self.proto_name
        node_id += 1
        
        needed_groups = set()
        for lang in self.leaf_languages:
            group = self.LANGUAGE_GROUPS.get(lang)
            if group:
                needed_groups.add(group)
                current = group
                while current in self.GROUP_HIERARCHY:
                    parent = self.GROUP_HIERARCHY[current]
                    if parent != 'proto':
                        needed_groups.add(parent)
                    current = parent
        
        for group in sorted(needed_groups):
            if group not in self.node_to_id:
                self.node_to_id[group] = node_id
                self.id_to_node[node_id] = group
                node_id += 1
        
        self.leaf_node_ids = []
        for lang in self.leaf_languages:
            self.node_to_id[lang] = node_id
            self.id_to_node[node_id] = lang
            self.leaf_node_ids.append(node_id)
            node_id += 1
        
        self.num_nodes = node_id
        self.edges = self._build_edges()
        
        print(f"\n  Tree structure:")
        print(f"    Root (proto-language): {self.proto_name}")
        print(f"    Total nodes: {self.num_nodes}")
        print(f"    Descendant languages: {len(self.leaf_languages)}")
        print(f"    Languages: {', '.join(self.leaf_languages)}")
    
    def _build_edges(self):
        edges = []
        for node_name, node_id in self.node_to_id.items():
            if node_name == self.proto_name:
                continue
            if node_name in self.leaf_languages:
                group = self.LANGUAGE_GROUPS.get(node_name)
                if group and group in self.node_to_id:
                    parent_id = self.node_to_id[group]
                    edges.append((parent_id, node_id))
                else:
                    edges.append((self.PROTO, node_id))
            elif node_name in self.GROUP_HIERARCHY:
                parent_name = self.GROUP_HIERARCHY[node_name]
                if parent_name == 'proto':
                    parent_id = self.PROTO
                else:
                    parent_id = self.node_to_id.get(parent_name, self.PROTO)
                edges.append((parent_id, node_id))
        return edges
    
    def get_edge_index(self):
        edges_list = []
        for parent, child in self.edges:
            edges_list.append([parent, child])
            edges_list.append([child, parent])
        return torch.tensor(edges_list, dtype=torch.long).t().contiguous()
    
    def get_leaf_mask(self):
        mask = torch.zeros(self.num_nodes, dtype=torch.bool)
        mask[self.leaf_node_ids] = True
        return mask
    
    def get_root_id(self):
        return self.PROTO
    
    def get_language_to_node_id(self):
        return {lang: self.node_to_id[lang] for lang in self.leaf_languages}


# ============================================================================
# Centroid Computation Methods
# ============================================================================

class CentroidComputer:
    """Various methods for computing centroid proto-forms."""
    
    @staticmethod
    def position_by_position(descendant_features, descendant_lengths, tree, max_proto_length):
        """
        Method 1: Position-by-position centroid.
        Simple averaging of phoneme features at each position.
        """
        device = descendant_features.device
        leaf_mask = tree.get_leaf_mask().to(device)
        batch_size = descendant_features.shape[0]
        feature_dim = descendant_features.shape[-1]
        
        proto_forms = []
        
        for b in range(batch_size):
            # Find max length among descendants
            max_len = 0
            for node_id in range(tree.num_nodes):
                if leaf_mask[node_id]:
                    max_len = max(max_len, descendant_lengths[b, node_id].item())
            
            max_len = min(max_len, max_proto_length)
            proto_seq = []
            
            for pos in range(max_len):
                # Collect all phoneme vectors at this position
                phonemes = []
                
                for node_id in range(tree.num_nodes):
                    if not leaf_mask[node_id]:
                        continue
                    
                    desc_len = descendant_lengths[b, node_id].item()
                    if pos < desc_len:
                        phoneme = descendant_features[b, node_id, pos, :]
                        phonemes.append(phoneme)
                
                if len(phonemes) == 0:
                    break
                
                # CENTROID: Simple average in feature space
                centroid = torch.stack(phonemes).mean(dim=0)
                proto_seq.append(centroid)
            
            # Pad to max_proto_length
            if len(proto_seq) < max_proto_length:
                padding = torch.zeros(max_proto_length - len(proto_seq), feature_dim, device=device)
                proto_tensor = torch.cat([torch.stack(proto_seq), padding], dim=0)
            else:
                proto_tensor = torch.stack(proto_seq[:max_proto_length])
            
            proto_forms.append(proto_tensor)
        
        return torch.stack(proto_forms)  # (batch, max_proto_length, feature_dim)
    
    @staticmethod
    def dtw_aligned(descendant_features, descendant_lengths, tree, max_proto_length):
        """
        Method 2: DTW-aligned averaging.
        Use Dynamic Time Warping to align sequences, then average.
        """
        device = descendant_features.device
        leaf_mask = tree.get_leaf_mask().to(device)
        batch_size = descendant_features.shape[0]
        feature_dim = descendant_features.shape[-1]
        
        proto_forms = []
        
        for b in range(batch_size):
            # Collect all descendant sequences
            sequences = []
            for node_id in range(tree.num_nodes):
                if not leaf_mask[node_id]:
                    continue
                
                desc_len = descendant_lengths[b, node_id].item()
                if desc_len > 0:
                    seq = descendant_features[b, node_id, :desc_len, :]
                    sequences.append(seq)
            
            if len(sequences) == 0:
                proto_forms.append(torch.zeros(max_proto_length, feature_dim, device=device))
                continue
            
            # Use first sequence as reference for alignment
            reference = sequences[0]
            ref_len = reference.shape[0]
            
            # Align all sequences to reference using simple linear interpolation
            # (True DTW is expensive; this is a fast approximation)
            aligned_sequences = []
            
            for seq in sequences:
                seq_len = seq.shape[0]
                
                # Interpolate sequence to match reference length
                if seq_len == ref_len:
                    aligned_sequences.append(seq)
                else:
                    # Linear interpolation
                    indices = torch.linspace(0, seq_len - 1, ref_len, device=device)
                    indices_floor = indices.long()
                    indices_ceil = torch.clamp(indices_floor + 1, max=seq_len - 1)
                    weights = indices - indices_floor.float()
                    
                    interpolated = []
                    for i in range(ref_len):
                        floor_idx = indices_floor[i]
                        ceil_idx = indices_ceil[i]
                        weight = weights[i]
                        
                        interp_phoneme = (1 - weight) * seq[floor_idx] + weight * seq[ceil_idx]
                        interpolated.append(interp_phoneme)
                    
                    aligned_sequences.append(torch.stack(interpolated))
            
            # Average aligned sequences
            aligned_stack = torch.stack(aligned_sequences)
            proto_aligned = aligned_stack.mean(dim=0)
            
            # Adjust to target length
            if proto_aligned.shape[0] > max_proto_length:
                proto_seq = proto_aligned[:max_proto_length]
            elif proto_aligned.shape[0] < max_proto_length:
                padding = torch.zeros(max_proto_length - proto_aligned.shape[0], feature_dim, device=device)
                proto_seq = torch.cat([proto_aligned, padding], dim=0)
            else:
                proto_seq = proto_aligned
            
            proto_forms.append(proto_seq)
        
        return torch.stack(proto_forms)
    
    @staticmethod
    def sequence_embedding(descendant_features, descendant_lengths, tree, max_proto_length, encoder, decoder):
        """
        Method 3: Sequence embedding averaging.
        Encode each descendant into fixed-size vector, average, decode.
        """
        device = descendant_features.device
        leaf_mask = tree.get_leaf_mask().to(device)
        batch_size = descendant_features.shape[0]
        feature_dim = descendant_features.shape[-1]
        
        proto_forms = []
        
        for b in range(batch_size):
            # Encode all descendants
            embeddings = []
            
            for node_id in range(tree.num_nodes):
                if not leaf_mask[node_id]:
                    continue
                
                desc_len = descendant_lengths[b, node_id].item()
                if desc_len > 0:
                    seq = descendant_features[b, node_id, :desc_len, :]
                    # Encode sequence to fixed-size vector
                    with torch.no_grad():
                        embedding = encoder(seq.unsqueeze(0))  # (1, embedding_dim)
                    embeddings.append(embedding.squeeze(0))
            
            if len(embeddings) == 0:
                proto_forms.append(torch.zeros(max_proto_length, feature_dim, device=device))
                continue
            
            # Average embeddings
            avg_embedding = torch.stack(embeddings).mean(dim=0)
            
            # Decode to proto sequence
            with torch.no_grad():
                proto_seq = decoder(avg_embedding.unsqueeze(0), max_proto_length)  # (1, max_len, feature_dim)
            
            proto_forms.append(proto_seq.squeeze(0))
        
        return torch.stack(proto_forms)
    
    @staticmethod
    def continuous_path(descendant_features, descendant_lengths, tree, max_proto_length):
        """
        Method 4: Continuous path averaging.
        Treat each sequence as a parameterized curve, average curves.
        """
        device = descendant_features.device
        leaf_mask = tree.get_leaf_mask().to(device)
        batch_size = descendant_features.shape[0]
        feature_dim = descendant_features.shape[-1]
        
        proto_forms = []
        
        for b in range(batch_size):
            # Collect all descendant sequences
            sequences = []
            for node_id in range(tree.num_nodes):
                if not leaf_mask[node_id]:
                    continue
                
                desc_len = descendant_lengths[b, node_id].item()
                if desc_len > 0:
                    seq = descendant_features[b, node_id, :desc_len, :].cpu().numpy()
                    sequences.append(seq)
            
            if len(sequences) == 0:
                proto_forms.append(torch.zeros(max_proto_length, feature_dim, device=device))
                continue
            
            # Parameterize each sequence as a function of t ∈ [0, 1]
            # Sample each curve at uniform points
            num_samples = max_proto_length
            t_values = np.linspace(0, 1, num_samples)
            
            sampled_curves = []
            
            for seq in sequences:
                seq_len = seq.shape[0]
                # Original t values for this sequence
                t_orig = np.linspace(0, 1, seq_len)
                
                # Interpolate each feature dimension
                sampled_seq = []
                for feat_idx in range(feature_dim):
                    # Interpolation function for this feature
                    interp_func = interp1d(t_orig, seq[:, feat_idx], kind='linear', fill_value='extrapolate')
                    sampled_values = interp_func(t_values)
                    sampled_seq.append(sampled_values)
                
                sampled_seq = np.stack(sampled_seq, axis=1)  # (num_samples, feature_dim)
                sampled_curves.append(sampled_seq)
            
            # Average curves
            avg_curve = np.mean(sampled_curves, axis=0)  # (num_samples, feature_dim)
            
            # Convert back to tensor
            proto_seq = torch.tensor(avg_curve, dtype=torch.float32, device=device)
            proto_forms.append(proto_seq)
        
        return torch.stack(proto_forms)


# ============================================================================
# Sequence Encoder/Decoder (for embedding method)
# ============================================================================

class SequenceEncoder(nn.Module):
    """Encode variable-length sequence to fixed-size vector."""
    
    def __init__(self, feature_dim, embedding_dim):
        super().__init__()
        self.lstm = nn.LSTM(feature_dim, embedding_dim, batch_first=True, bidirectional=True)
        self.projection = nn.Linear(embedding_dim * 2, embedding_dim)
    
    def forward(self, seq):
        """
        Args:
            seq: (batch, seq_len, feature_dim)
        Returns:
            embedding: (batch, embedding_dim)
        """
        output, (hidden, cell) = self.lstm(seq)
        # Concatenate final hidden states from both directions
        hidden = torch.cat([hidden[0], hidden[1]], dim=1)  # (batch, embedding_dim*2)
        embedding = self.projection(hidden)
        return embedding


class SequenceDecoder(nn.Module):
    """Decode fixed-size vector to variable-length sequence."""
    
    def __init__(self, embedding_dim, feature_dim):
        super().__init__()
        self.feature_dim = feature_dim
        self.lstm = nn.LSTM(embedding_dim, embedding_dim, batch_first=True)
        self.output_projection = nn.Linear(embedding_dim, feature_dim)
    
    def forward(self, embedding, target_length):
        """
        Args:
            embedding: (batch, embedding_dim)
            target_length: int
        Returns:
            sequence: (batch, target_length, feature_dim)
        """
        batch_size = embedding.shape[0]
        
        # Repeat embedding for each time step
        repeated = embedding.unsqueeze(1).repeat(1, target_length, 1)
        
        # Pass through LSTM
        output, _ = self.lstm(repeated)
        
        # Project to feature space
        sequence = self.output_projection(output)
        sequence = torch.tanh(sequence)
        
        return sequence


# ============================================================================
# Dataset
# ============================================================================

class CognateDataset(Dataset):
    """Dataset of cognate sets."""
    
    def __init__(self, csv_file, tree, max_length=50, has_ground_truth=True,
                 ground_truth_column='latin'):
        self.tree = tree
        self.max_length = max_length
        self.feature_dim = 24
        self.has_ground_truth = has_ground_truth
        self.ground_truth_column = ground_truth_column
        
        import sys
        csv.field_size_limit(sys.maxsize)
        
        self.cognate_sets = []
        self.concepts = []
        self.english_glosses = []
        
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            
            for row in reader:
                cognate_set = {}
                valid = True
                
                ground_truth_features = []
                if has_ground_truth and ground_truth_column in row:
                    ground_truth_features = self._parse_features(row[ground_truth_column])
                
                for lang in tree.leaf_languages:
                    features = self._parse_features(row[lang])
                    if len(features) == 0:
                        valid = False
                        break
                    cognate_set[lang] = features
                
                if valid:
                    english = row.get('english', row.get('concept', '')).strip()
                    if not english:
                        english = row.get('concept', 'unknown')
                    
                    self.cognate_sets.append({
                        'descendant': cognate_set,
                        'proto': ground_truth_features if has_ground_truth else [],
                        'concept': row.get('concept', ''),
                        'english': english
                    })
                    self.concepts.append(row.get('concept', ''))
                    self.english_glosses.append(english)
        
        print(f"  Loaded {len(self.cognate_sets)} valid cognate sets")
        if has_ground_truth:
            print(f"  Ground truth available for validation")
    
    def _parse_features(self, json_string):
        if not json_string or json_string == '[]':
            return []
        try:
            return json.loads(json_string)
        except:
            return []
    
    def __len__(self):
        return len(self.cognate_sets)
    
    def __getitem__(self, idx):
        cognate_set = self.cognate_sets[idx]
        
        features = torch.zeros(self.tree.num_nodes, self.max_length, self.feature_dim)
        lengths = torch.zeros(self.tree.num_nodes, dtype=torch.long)
        
        lang_to_node = self.tree.get_language_to_node_id()
        for lang, node_id in lang_to_node.items():
            lang_features = cognate_set['descendant'][lang]
            seq_len = min(len(lang_features), self.max_length)
            
            if seq_len > 0:
                features[node_id, :seq_len, :] = torch.tensor(lang_features[:seq_len])
                lengths[node_id] = seq_len
        
        proto_features = cognate_set['proto']
        proto_length = min(len(proto_features), self.max_length) if proto_features else 0
        proto_target = torch.zeros(self.max_length, self.feature_dim)
        if proto_length > 0:
            proto_target[:proto_length, :] = torch.tensor(proto_features[:proto_length])
        
        return features, lengths, proto_target, torch.tensor(proto_length), idx


# ============================================================================
# Model Components
# ============================================================================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:x.size(1), :]


class SimpleGNNLayer(nn.Module):
    """Simple GNN layer for sound change propagation."""
    
    def __init__(self, hidden_dim, dropout=0.1):
        super().__init__()
        self.edge_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.update_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.norm = nn.LayerNorm(hidden_dim)
    
    def forward(self, node_features, edge_index):
        batch_size, num_nodes, hidden_dim = node_features.shape
        
        all_messages = [[] for _ in range(num_nodes)]
        
        for i in range(edge_index.shape[1]):
            src, dst = edge_index[0, i].item(), edge_index[1, i].item()
            src_feat = node_features[:, src, :]
            dst_feat = node_features[:, dst, :]
            edge_feat = torch.cat([src_feat, dst_feat], dim=-1)
            message = self.edge_net(edge_feat)
            all_messages[dst].append(message)
        
        updated_features = []
        for n in range(num_nodes):
            if len(all_messages[n]) == 0:
                updated_features.append(node_features[:, n, :])
            else:
                aggregated = torch.stack(all_messages[n]).mean(dim=0)
                combined = torch.cat([node_features[:, n, :], aggregated], dim=-1)
                updated = self.update_net(combined)
                updated_features.append(updated)
        
        updated_features = torch.stack(updated_features, dim=1)
        return self.norm(node_features + updated_features)


# ============================================================================
# Main Model: Centroid + Decoder
# ============================================================================

class CentroidBasedReconstructor(nn.Module):
    """
    Proto-language reconstruction with deterministic centroid baseline.
    
    NO learned proto-embeddings!
    Proto is computed purely from descendants using centroid methods.
    """
    
    def __init__(self, feature_dim, hidden_dim, num_layers, tree, max_length,
                 centroid_method='position', dropout=0.1):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.tree = tree
        self.max_length = max_length
        self.centroid_method = centroid_method
        
        # Centroid computer (no parameters)
        self.centroid_computer = CentroidComputer()
        
        # For embedding method, need encoder/decoder
        if centroid_method == 'embedding':
            self.seq_encoder = SequenceEncoder(feature_dim, hidden_dim)
            self.seq_decoder = SequenceDecoder(hidden_dim, feature_dim)
        
        # Proto and descendant encoding
        self.input_projection = nn.Linear(feature_dim, hidden_dim)
        self.pos_encoder = PositionalEncoding(hidden_dim, max_length)
        
        # GNN for sound change propagation
        self.gnn_layers = nn.ModuleList([
            SimpleGNNLayer(hidden_dim, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        # Decoder
        self.decoder_lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, feature_dim),
            nn.Tanh()
        )
    
    def compute_proto_centroid(self, features, lengths):
        """Compute proto-form using selected centroid method."""
        if self.centroid_method == 'position':
            return self.centroid_computer.position_by_position(
                features, lengths, self.tree, self.max_length
            )
        elif self.centroid_method == 'dtw':
            return self.centroid_computer.dtw_aligned(
                features, lengths, self.tree, self.max_length
            )
        elif self.centroid_method == 'embedding':
            return self.centroid_computer.sequence_embedding(
                features, lengths, self.tree, self.max_length,
                self.seq_encoder, self.seq_decoder
            )
        elif self.centroid_method == 'path':
            return self.centroid_computer.continuous_path(
                features, lengths, self.tree, self.max_length
            )
        else:
            raise ValueError(f"Unknown centroid method: {self.centroid_method}")
    
    def forward(self, features, lengths, edge_index):
        """
        Args:
            features: (batch, num_nodes, max_len, feature_dim) - descendants
            lengths: (batch, num_nodes)
            edge_index: (2, num_edges)
        
        Returns:
            reconstructed: (batch, num_nodes, max_len, feature_dim)
            proto_centroid: (batch, max_len, feature_dim)
        """
        batch_size, num_nodes, max_len, _ = features.shape
        device = features.device
        
        # STEP 1: Compute proto-form via centroid (DETERMINISTIC!)
        with torch.no_grad():  # No gradients through centroid computation
            proto_centroid = self.compute_proto_centroid(features, lengths)
        
        # STEP 2: Encode proto-form
        proto_embedded = self.input_projection(proto_centroid)
        proto_embedded = self.pos_encoder(proto_embedded)
        
        # Pool to single vector per example
        proto_representation = proto_embedded.mean(dim=1)  # (batch, hidden_dim)
        
        # STEP 3: Initialize node features with proto
        root_id = self.tree.get_root_id()
        node_features = torch.zeros(batch_size, num_nodes, self.hidden_dim, device=device)
        node_features[:, root_id, :] = proto_representation
        
        # STEP 4: Propagate through GNN (learn sound changes)
        for gnn_layer in self.gnn_layers:
            node_features = gnn_layer(node_features, edge_index)
        
        # STEP 5: Decode each node
        reconstructed_all = []
        
        for n in range(num_nodes):
            context = node_features[:, n, :].unsqueeze(1).repeat(1, max_len, 1)
            decoded, _ = self.decoder_lstm(context)
            output = self.output_projection(decoded)
            reconstructed_all.append(output)
        
        reconstructed = torch.stack(reconstructed_all, dim=1)
        
        return reconstructed, proto_centroid


# ============================================================================
# Loss Functions
# ============================================================================

def compute_reconstruction_loss(reconstructed, observed, lengths, tree):
    """Compute reconstruction loss on descendants only."""
    batch_size = observed.shape[0]
    device = observed.device
    leaf_mask = tree.get_leaf_mask().to(device)
    
    total_loss = 0.0
    total_positions = 0
    
    for b in range(batch_size):
        for node_id in range(tree.num_nodes):
            if not leaf_mask[node_id]:
                continue
            
            seq_len = lengths[b, node_id].item()
            if seq_len == 0:
                continue
            
            pred = reconstructed[b, node_id, :seq_len, :]
            obs = observed[b, node_id, :seq_len, :]
            
            total_loss += F.mse_loss(pred, obs, reduction='sum')
            total_positions += seq_len * obs.shape[-1]
    
    return total_loss / max(total_positions, 1)


def compute_validation_loss(predicted_proto, target_proto, target_length):
    """Validation against ground truth."""
    batch_size = predicted_proto.shape[0]
    
    total_loss = 0.0
    count = 0
    
    for b in range(batch_size):
        length = target_length[b].item()
        if length == 0:
            continue
        
        pred = predicted_proto[b, :length, :]
        target = target_proto[b, :length, :]
        
        loss = F.mse_loss(pred, target)
        total_loss += loss
        count += 1
    
    return total_loss / max(count, 1)


# ============================================================================
# Training
# ============================================================================

def train_epoch(model, dataloader, optimizer, device, tree):
    """Train for one epoch."""
    model.train()
    
    total_loss = 0.0
    num_batches = 0
    val_loss = 0.0
    
    edge_index = tree.get_edge_index().to(device)
    
    iterator = tqdm(dataloader, desc="  Training") if HAS_TQDM else dataloader
    
    for features, lengths, proto_target, proto_length, _ in iterator:
        features = features.to(device)
        lengths = lengths.to(device)
        proto_target = proto_target.to(device)
        proto_length = proto_length.to(device)
        
        optimizer.zero_grad()
        
        # Forward
        reconstructed, proto_centroid = model(features, lengths, edge_index)
        
        # Loss: Only reconstruction (proto is deterministic)
        loss = compute_reconstruction_loss(reconstructed, features, lengths, tree)
        
        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        # Validation (not used for training)
        with torch.no_grad():
            if proto_length.sum() > 0:
                v_loss = compute_validation_loss(proto_centroid, proto_target, proto_length)
                val_loss += v_loss.item()
        
        if HAS_TQDM:
            iterator.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return {
        'reconstruction': total_loss / num_batches,
        'validation': val_loss / num_batches if num_batches > 0 else 0.0
    }


# ============================================================================
# Feature to IPA Conversion
# ============================================================================

def features_to_ipa(feature_vectors, threshold=0.3):
    """Convert feature vectors to IPA."""
    if not HAS_PANPHON:
        return "[panphon not installed]"
    
    ft = panphon.FeatureTable()
    feature_names = ft.names
    
    result = []
    
    for feature_vec in feature_vectors:
        feature_dict = {}
        for i, name in enumerate(feature_names):
            value = feature_vec[i]
            if value > threshold:
                feature_dict[name] = 1
            elif value < -threshold:
                feature_dict[name] = -1
            else:
                feature_dict[name] = 0
        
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
    mapping = {
        'p': 'p', 'b': 'b', 't': 't', 'd': 'd', 'k': 'k', 'g': 'g',
        'f': 'f', 'v': 'v', 's': 's', 'z': 'z', 'ʃ': 'sh', 'ʒ': 'zh',
        'h': 'h', 'm': 'm', 'n': 'n', 'ŋ': 'ng', 'l': 'l', 'r': 'r',
        'w': 'w', 'j': 'y', 'tʃ': 'ch', 'dʒ': 'j',
        'i': 'ee', 'e': 'eh', 'ɛ': 'eh', 'a': 'ah', 'ɑ': 'ah',
        'o': 'oh', 'u': 'oo', 'ə': 'uh', 'y': 'ue',
        'ː': '', 'ˈ': '', 'ˌ': '', '.': '',
    }
    
    result = []
    i = 0
    while i < len(ipa_text):
        if i < len(ipa_text) - 1:
            two_char = ipa_text[i:i+2]
            if two_char in mapping:
                result.append(mapping[two_char])
                i += 2
                continue
        
        char = ipa_text[i]
        if char in mapping:
            result.append(mapping[char])
        elif char.isalpha() and ord(char) < 128:
            result.append(char)
        i += 1
    
    return ''.join(result).strip()


# ============================================================================
# Demonstration
# ============================================================================

def demonstrate_reconstruction(model, dataset, device, tree, num_examples=10):
    """Show reconstruction examples."""
    print("\n" + "="*80)
    print("PROTO-LANGUAGE RECONSTRUCTION EXAMPLES")
    print("="*80)
    print(f"Method: Deterministic {model.centroid_method} centroid + learned decoder")
    print("="*80)
    
    model.eval()
    edge_index = tree.get_edge_index().to(device)
    
    indices = random.sample(range(len(dataset)), min(num_examples, len(dataset)))
    
    total_ipa_acc = 0
    total_eng_acc = 0
    count = 0
    
    for idx in indices:
        features, lengths, proto_target, proto_length, _ = dataset[idx]
        
        features = features.unsqueeze(0).to(device)
        lengths = lengths.unsqueeze(0).to(device)
        
        with torch.no_grad():
            _, proto_centroid = model(features, lengths, edge_index)
        
        # Determine actual length
        centroid_norms = proto_centroid[0].norm(dim=-1)
        active_len = (centroid_norms > 0.1).sum().item()
        actual_len = min(active_len, proto_length.item()) if proto_length.item() > 0 else active_len
        
        predicted_seq = proto_centroid[0, :actual_len, :].cpu().numpy()
        predicted_ipa = features_to_ipa(predicted_seq)
        predicted_eng = ipa_to_english_pronunciation(predicted_ipa)
        
        cognate_set = dataset.cognate_sets[idx]
        english_gloss = cognate_set['english']
        concept_id = cognate_set['concept']
        
        print(f"\n{'─'*80}")
        print(f"Concept: {english_gloss}")
        if english_gloss != concept_id and concept_id:
            print(f"         (ID: {concept_id})")
        print(f"{'─'*80}")
        
        # Show descendants
        lang_to_node = tree.get_language_to_node_id()
        print("\nDESCENDANT LANGUAGES (observed):")
        for lang in sorted(tree.leaf_languages):
            node_id = lang_to_node[lang]
            lang_len = lengths[0, node_id].item()
            if lang_len > 0:
                lang_features = features[0, node_id, :lang_len, :].cpu().numpy()
                lang_ipa = features_to_ipa(lang_features)
                lang_eng = ipa_to_english_pronunciation(lang_ipa)
                print(f"  {lang:12s}: {lang_eng:30s} [{lang_ipa}]")
        
        print(f"\nPROTO-LANGUAGE RECONSTRUCTION ({model.centroid_method} centroid):")
        print(f"  Predicted:    {predicted_eng:30s} [{predicted_ipa}]")
        
        if proto_length.item() > 0:
            target_seq = proto_target[:proto_length.item(), :].numpy()
            target_ipa = features_to_ipa(target_seq)
            target_eng = ipa_to_english_pronunciation(target_ipa)
            
            print(f"  Ground Truth: {target_eng:30s} [{target_ipa}]")
            
            if len(predicted_ipa) > 0 and len(target_ipa) > 0:
                matches = sum(1 for p, t in zip(predicted_ipa, target_ipa) if p == t)
                ipa_acc = matches / max(len(predicted_ipa), len(target_ipa)) * 100
                
                eng_matches = sum(1 for p, t in zip(predicted_eng, target_eng) if p == t)
                eng_acc = eng_matches / max(len(predicted_eng), len(target_eng)) * 100 if max(len(predicted_eng), len(target_eng)) > 0 else 0
                
                print(f"\n  Accuracy vs Ground Truth:")
                print(f"    IPA:           {ipa_acc:5.1f}% ({matches}/{max(len(predicted_ipa), len(target_ipa))})")
                print(f"    Pronunciation: {eng_acc:5.1f}%")
                
                total_ipa_acc += ipa_acc
                total_eng_acc += eng_acc
                count += 1
    
    if count > 0:
        print(f"\n{'='*80}")
        print(f"AVERAGE ACCURACY VS GROUND TRUTH:")
        print(f"  IPA:           {total_ipa_acc/count:5.1f}%")
        print(f"  Pronunciation: {total_eng_acc/count:5.1f}%")
        print(f"{'='*80}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Centroid-based proto-language reconstruction')
    
    # Data
    parser.add_argument('--data', type=str, required=True, help='Path to training CSV')
    parser.add_argument('--max-length', type=int, default=20, help='Max sequence length')
    
    # Centroid method
    parser.add_argument('--centroid-method', type=str, default='position',
                       choices=['position', 'dtw', 'embedding', 'path'],
                       help='Centroid computation method')
    
    # Model
    parser.add_argument('--hidden-dim', type=int, default=256, help='Hidden dimension')
    parser.add_argument('--num-layers', type=int, default=3, help='Number of GNN layers')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    
    # Training
    parser.add_argument('--epochs', type=int, default=30, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    # Evaluation
    parser.add_argument('--show-examples-every', type=int, default=5, help='Show examples every N epochs')
    parser.add_argument('--num-examples', type=int, default=5, help='Number of examples to show')
    
    # Settings
    parser.add_argument('--proto-name', type=str, default='proto', help='Name for proto node')
    parser.add_argument('--ground-truth-column', type=str, default='latin', help='Ground truth column name')
    parser.add_argument('--save-model', type=str, default='', help='Path to save model')
    
    # Lite mode
    parser.add_argument('--lite', action='store_true', help='Use lite mode')
    
    args = parser.parse_args()
    
    if args.lite:
        print("\n🔧 LITE MODE ENABLED")
        print(f"  Hidden dim: {args.hidden_dim} → 128")
        print(f"  Num layers: {args.num_layers} → 2")
        print(f"  Batch size: {args.batch_size} → 8")
        print()
        args.hidden_dim = 128
        args.num_layers = 2
        args.batch_size = 8
    
    # Set seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Detect languages
    print("\nDetecting descendant languages from data...")
    import sys
    csv.field_size_limit(sys.maxsize)
    
    with open(args.data, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        excluded = ['concept', 'english', args.ground_truth_column]
        languages = [field for field in fieldnames if field not in excluded]
    
    print(f"Found {len(languages)} descendant languages: {', '.join(languages)}")
    
    # Build tree
    print(f"\nBuilding phylogenetic tree...")
    tree = FlexiblePhylogeneticTree(languages, proto_name=args.proto_name)
    
    # Load dataset
    print(f"\nLoading cognate data from {args.data}...")
    dataset = CognateDataset(
        args.data, tree,
        max_length=args.max_length,
        has_ground_truth=True,
        ground_truth_column=args.ground_truth_column
    )
    
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    # Initialize model
    print(f"\nInitializing proto-language reconstructor...")
    print(f"  Centroid method: {args.centroid_method}")
    
    model = CentroidBasedReconstructor(
        feature_dim=24,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        tree=tree,
        max_length=args.max_length,
        centroid_method=args.centroid_method,
        dropout=args.dropout
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    print(f"  (Proto-forms are deterministic - not learned!)")
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=0.01
    )
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.1
    )
    
    # Training
    print("\n" + "="*80)
    print("CENTROID-BASED PROTO-LANGUAGE RECONSTRUCTION")
    print("="*80)
    print(f"Method: {args.centroid_method.upper()} centroid (deterministic)")
    print("Training: Only decoder learns (proto is computed from centroid)")
    print("="*80)
    
    best_loss = float('inf')
    
    for epoch in range(args.epochs):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"{'='*80}")
        
        # Train
        metrics = train_epoch(model, train_loader, optimizer, device, tree)
        
        # Print metrics
        print(f"\nMetrics:")
        print(f"  Reconstruction Loss: {metrics['reconstruction']:.4f}")
        print(f"  Validation Loss:     {metrics['validation']:.4f}")
        print(f"  Learning Rate:       {optimizer.param_groups[0]['lr']:.6f}")
        
        scheduler.step()
        
        # Save best
        if metrics['reconstruction'] < best_loss:
            best_loss = metrics['reconstruction']
            
            if args.save_model:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'metrics': metrics,
                    'args': vars(args)
                }, args.save_model)
                print(f"  ✓ Saved best model")
        
        # Show examples
        if args.show_examples_every > 0 and ((epoch + 1) % args.show_examples_every == 0 or epoch == args.epochs - 1):
            demonstrate_reconstruction(model, dataset, device, tree, args.num_examples)
    
    # Final examples
    print(f"\n\n{'='*80}")
    print(f"FINAL RECONSTRUCTION EXAMPLES")
    print(f"{'='*80}")
    
    demonstrate_reconstruction(model, dataset, device, tree, args.num_examples)
    
    print(f"\n{'='*80}")
    print("TRAINING COMPLETE")
    print(f"{'='*80}")
    if args.save_model:
        print(f"Model saved to: {args.save_model}")
    print(f"Best reconstruction loss: {best_loss:.4f}")
    print(f"\nCentroid method: {args.centroid_method}")
    print("Proto-forms computed deterministically from descendants!")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
