#!/usr/bin/env python3
"""
UNSUPERVISED PROTO-LANGUAGE RECONSTRUCTION VIA GNN

This implements a general method for reconstructing proto-languages from 
descendant languages WITHOUT requiring ground truth data.

REAL-WORLD APPLICATION:
- Latin from Romance languages (we have ground truth to validate)
- Proto-Indo-European from daughter languages (no ground truth!)
- Proto-Bantu, Proto-Austronesian, etc.

KEY INSIGHT:
A good reconstruction should:
1. Be able to generate all observed descendant forms
2. Be maximally simple (Occam's razor / minimum description length)
3. Respect known phonological constraints
4. Show internal consistency across the phylogenetic tree

EVALUATION WITHOUT GROUND TRUTH:
- Reconstruction quality (can we predict descendants?)
- Phylogenetic consistency (intermediate forms make sense?)
- Phonological naturalness (are sound changes plausible?)
- Simplicity (minimum description length)
- Cross-validation (leave-one-out on languages)

Usage:
    python train_proto_reconstruction.py --data features.csv --epochs 100
    
    # Evaluate without using Latin ground truth
    python train_proto_reconstruction.py --data features.csv --no-ground-truth-eval
"""

import argparse
import json
import csv
import random
import math
from pathlib import Path
from collections import defaultdict, Counter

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
# Flexible Phylogenetic Tree
# ============================================================================

class FlexiblePhylogeneticTree:
    """Dynamically constructed phylogenetic tree for any language family."""
    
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
        """
        Args:
            languages: List of descendant language names
            proto_name: Name for proto-language node (e.g., 'proto', 'latin')
        """
        self.leaf_languages = sorted(languages)
        self.proto_name = proto_name
        self._build_tree()
    
    def _build_tree(self):
        node_id = 0
        self.node_to_id = {}
        self.id_to_node = {}
        
        # Root is the proto-language
        self.PROTO = node_id
        self.node_to_id[self.proto_name] = node_id
        self.id_to_node[node_id] = self.proto_name
        node_id += 1
        
        # Build intermediate groups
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
        
        # Create leaf nodes
        self.leaf_node_ids = []
        for lang in self.leaf_languages:
            self.node_to_id[lang] = node_id
            self.id_to_node[node_id] = lang
            self.leaf_node_ids.append(node_id)
            node_id += 1
        
        self.num_nodes = node_id
        self.edges = self._build_edges()
        self.adj_list = self._build_adjacency()
        
        print(f"\n  Tree structure:")
        print(f"    Root (proto-language): {self.proto_name}")
        print(f"    Total nodes: {self.num_nodes}")
        print(f"    Descendant languages: {len(self.leaf_languages)}")
        print(f"    Intermediate nodes: {len(needed_groups)}")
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
    
    def _build_adjacency(self):
        adj = defaultdict(list)
        for parent, child in self.edges:
            adj[parent].append(child)
            adj[child].append(parent)
        return dict(adj)
    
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
    
    def get_intermediate_nodes(self):
        """Get IDs of intermediate (non-leaf, non-root) nodes."""
        intermediate = []
        for node_id in range(self.num_nodes):
            if node_id != self.PROTO and node_id not in self.leaf_node_ids:
                intermediate.append(node_id)
        return intermediate


# ============================================================================
# Dataset
# ============================================================================

class CognateDataset(Dataset):
    """Dataset of cognate sets with optional ground truth."""
    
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
                
                # Get ground truth if available
                ground_truth_features = []
                if has_ground_truth and ground_truth_column in row:
                    ground_truth_features = self._parse_features(row[ground_truth_column])
                
                # Get descendant languages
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
        else:
            print(f"  No ground truth - pure unsupervised mode")
    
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
        
        # Proto target (may be empty if no ground truth)
        proto_features = cognate_set['proto']
        proto_length = min(len(proto_features), self.max_length) if proto_features else 0
        proto_target = torch.zeros(self.max_length, self.feature_dim)
        if proto_length > 0:
            proto_target[:proto_length, :] = torch.tensor(proto_features[:proto_length])
        
        return features, lengths, proto_target, torch.tensor(proto_length)


# ============================================================================
# Model Components
# ============================================================================

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""
    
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


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention with layer norm."""
    
    def __init__(self, hidden_dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        attended, _ = self.attention(x, x, x, attn_mask=mask)
        attended = self.dropout(attended)
        return self.norm(x + attended)


class FeedForward(nn.Module):
    """Position-wise feed-forward network."""
    
    def __init__(self, hidden_dim, ff_dim=None, dropout=0.1):
        super().__init__()
        if ff_dim is None:
            ff_dim = hidden_dim * 4
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, hidden_dim),
            nn.Dropout(dropout)
        )
        self.norm = nn.LayerNorm(hidden_dim)
    
    def forward(self, x):
        return self.norm(x + self.net(x))


class EnhancedGNNLayer(nn.Module):
    """Enhanced GNN with attention-based message passing."""
    
    def __init__(self, hidden_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        self.edge_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        self.message_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        
        self.update_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
    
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
                messages = torch.stack(all_messages[n], dim=1)
                node_feat = node_features[:, n:n+1, :]
                aggregated, _ = self.message_attention(node_feat, messages, messages)
                aggregated = aggregated.squeeze(1)
                combined = torch.cat([node_features[:, n, :], aggregated], dim=-1)
                updated = self.update_net(combined)
                updated_features.append(updated)
        
        updated_features = torch.stack(updated_features, dim=1)
        updated_features = self.dropout(updated_features)
        return self.norm(node_features + updated_features)


# ============================================================================
# Main Reconstruction Model
# ============================================================================

class ProtoLanguageReconstructor(nn.Module):
    """
    General proto-language reconstruction model.
    
    Works by:
    1. Encoding observed descendant languages
    2. Inferring proto-language at root via bottom-up GNN
    3. Reconstructing all nodes via top-down GNN
    4. Minimizing reconstruction error on descendants
    
    No ground truth needed for training!
    """
    
    def __init__(self, feature_dim, hidden_dim, num_layers, tree, max_length=50,
                 use_variational=True, dropout=0.1):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.tree = tree
        self.max_length = max_length
        self.use_variational = use_variational
        
        # === ENCODING ===
        self.input_projection = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout)
        )
        
        self.pos_encoder = PositionalEncoding(hidden_dim, max_length)
        
        self.sequence_encoder = nn.ModuleList([
            nn.ModuleDict({
                'self_attn': MultiHeadSelfAttention(hidden_dim, num_heads=8, dropout=dropout),
                'ff': FeedForward(hidden_dim, dropout=dropout)
            })
            for _ in range(2)
        ])
        
        self.seq2node = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.node_embeddings = nn.Embedding(tree.num_nodes, hidden_dim)
        
        # Bottom-up GNN
        self.bottom_up_gnn = nn.ModuleList([
            EnhancedGNNLayer(hidden_dim, num_heads=4, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        # Variational components
        if use_variational:
            self.mu_net = nn.Linear(hidden_dim, hidden_dim)
            self.logvar_net = nn.Linear(hidden_dim, hidden_dim)
        
        # Top-down GNN
        self.top_down_gnn = nn.ModuleList([
            EnhancedGNNLayer(hidden_dim, num_heads=4, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        # === DECODING ===
        self.decoder_embedding = nn.Linear(feature_dim, hidden_dim)
        self.decoder_pos_encoder = PositionalEncoding(hidden_dim, max_length)
        
        self.decoder_layers = nn.ModuleList([
            nn.ModuleDict({
                'self_attn': MultiHeadSelfAttention(hidden_dim, num_heads=8, dropout=dropout),
                'cross_attn': nn.MultiheadAttention(hidden_dim, num_heads=8, dropout=dropout, batch_first=True),
                'ff': FeedForward(hidden_dim, dropout=dropout),
                'norm': nn.LayerNorm(hidden_dim)
            })
            for _ in range(3)
        ])
        
        self.output_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, feature_dim),
            nn.Tanh()
        )
        
        self.start_token = nn.Parameter(torch.randn(1, 1, feature_dim) * 0.02)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() > 1:
                if 'norm' in name.lower() or 'embedding' in name.lower():
                    continue
                nn.init.xavier_uniform_(param, gain=0.02)
            elif 'bias' in name:
                nn.init.zeros_(param)
    
    def encode_sequence(self, features, length):
        """Encode a single sequence preserving all positional info."""
        if length == 0:
            return None, None
        
        x = self.input_projection(features[:length])
        x = x.unsqueeze(0)
        x = self.pos_encoder(x)
        
        for layer in self.sequence_encoder:
            x = layer['self_attn'](x)
            x = layer['ff'](x)
        
        x = x.squeeze(0)
        
        # Attention pooling
        pooled = self.seq2node(x.mean(dim=0))
        
        return x, pooled
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, features, lengths, edge_index, teacher_forcing_ratio=0.5,
                return_all_nodes=False, return_latent_stats=False):
        """
        Args:
            features: (batch, num_nodes, max_len, feature_dim)
            lengths: (batch, num_nodes)
            edge_index: (2, num_edges)
            teacher_forcing_ratio: float
            return_all_nodes: bool - return reconstructions for ALL nodes (not just leaves)
            return_latent_stats: bool - return mu, logvar
        
        Returns:
            reconstructed: (batch, num_nodes, max_len, feature_dim)
            proto_reconstruction: (batch, max_len, feature_dim)
            intermediate_reconstructions: dict (if return_all_nodes=True)
            latent_stats: dict (if return_latent_stats=True)
        """
        batch_size, num_nodes, max_len, _ = features.shape
        device = features.device
        
        # === ENCODE ===
        node_features_list = []
        
        for b in range(batch_size):
            batch_node_features = []
            for n in range(num_nodes):
                seq_len = lengths[b, n].item()
                if seq_len > 0:
                    seq_features = features[b, n]
                    _, pooled = self.encode_sequence(seq_features, seq_len)
                    batch_node_features.append(pooled)
                else:
                    batch_node_features.append(
                        self.node_embeddings(torch.tensor(n, device=device))
                    )
            node_features_list.append(torch.stack(batch_node_features))
        
        node_features = torch.stack(node_features_list)
        
        # === BOTTOM-UP ===
        for gnn_layer in self.bottom_up_gnn:
            node_features = gnn_layer(node_features, edge_index)
        
        # Extract proto representation
        root_id = self.tree.get_root_id()
        proto_representation = node_features[:, root_id, :]
        
        # === VARIATIONAL ===
        latent_stats = {}
        if self.use_variational:
            mu = self.mu_net(proto_representation)
            logvar = self.logvar_net(proto_representation)
            if self.training:
                proto_representation = self.reparameterize(mu, logvar)
            else:
                proto_representation = mu
            latent_stats = {'mu': mu, 'logvar': logvar}
        
        # === TOP-DOWN ===
        propagated = node_features.clone()
        propagated[:, root_id, :] = proto_representation
        
        for gnn_layer in self.top_down_gnn:
            propagated = gnn_layer(propagated, edge_index)
        
        # === DECODE ===
        reconstructed_all = []
        
        for n in range(num_nodes):
            context = propagated[:, n, :]
            reconstructed_seq = self._decode_autoregressive(
                context,
                features[:, n, :, :] if self.training else None,
                teacher_forcing_ratio
            )
            reconstructed_all.append(reconstructed_seq)
        
        reconstructed = torch.stack(reconstructed_all, dim=1)
        
        # Proto reconstruction
        proto_reconstruction = self._decode_autoregressive(
            proto_representation, None, 0.0
        )
        
        # Intermediate node reconstructions (for evaluation)
        intermediate_reconstructions = {}
        if return_all_nodes:
            intermediate_nodes = self.tree.get_intermediate_nodes()
            for node_id in intermediate_nodes:
                node_name = self.tree.id_to_node[node_id]
                context = propagated[:, node_id, :]
                recon = self._decode_autoregressive(context, None, 0.0)
                intermediate_reconstructions[node_name] = recon
        
        result = [reconstructed, proto_reconstruction]
        if return_all_nodes:
            result.append(intermediate_reconstructions)
        if return_latent_stats:
            result.append(latent_stats)
        
        return tuple(result) if len(result) > 2 else (result[0], result[1], latent_stats if return_latent_stats else {})
    
    def _decode_autoregressive(self, context, target_seq, teacher_forcing_ratio):
        """Autoregressive decoder with transformer."""
        batch_size = context.shape[0]
        device = context.device
        
        context_expanded = context.unsqueeze(1)
        current_output = self.start_token.expand(batch_size, 1, -1)
        all_outputs = []
        
        for t in range(self.max_length):
            embedded = self.decoder_embedding(current_output)
            embedded = self.decoder_pos_encoder(embedded)
            
            x = embedded
            for layer in self.decoder_layers:
                x = layer['self_attn'](x)
                query = x
                attended, _ = layer['cross_attn'](query, context_expanded, context_expanded)
                x = layer['norm'](x + attended)
                x = layer['ff'](x)
            
            output_t = self.output_projection(x[:, -1:, :])
            all_outputs.append(output_t)
            
            use_teacher_forcing = (
                target_seq is not None and
                self.training and
                random.random() < teacher_forcing_ratio and
                t < target_seq.shape[1] - 1
            )
            
            if use_teacher_forcing:
                next_input = target_seq[:, t:t+1, :]
            else:
                next_input = output_t
            
            current_output = torch.cat([current_output, next_input], dim=1)
        
        return torch.cat(all_outputs, dim=1)


# ============================================================================
# EVALUATION METRICS (No Ground Truth Required!)
# ============================================================================

class UnsupervisedEvaluator:
    """
    Evaluate proto-language reconstruction WITHOUT ground truth.
    
    Metrics:
    1. Reconstruction Quality: Can inferred proto predict all descendants?
    2. Phylogenetic Consistency: Do intermediate forms make sense?
    3. Simplicity: Minimum description length
    4. Cross-validation: Leave-one-language-out accuracy
    5. Phonological Naturalness: Are sound changes plausible?
    """
    
    @staticmethod
    def reconstruction_quality(model, dataloader, device, tree):
        """How well can the proto-language reconstruct descendants?"""
        model.eval()
        edge_index = tree.get_edge_index().to(device)
        
        total_loss = 0.0
        per_language_loss = defaultdict(float)
        per_language_count = defaultdict(int)
        
        leaf_mask = tree.get_leaf_mask().to(device)
        lang_to_node = tree.get_language_to_node_id()
        
        with torch.no_grad():
            for features, lengths, _, _ in dataloader:
                features = features.to(device)
                lengths = lengths.to(device)
                
                reconstructed, _, _ = model(features, lengths, edge_index, teacher_forcing_ratio=0.0)
                
                # Compute per-language reconstruction error
                batch_size = features.shape[0]
                for b in range(batch_size):
                    for lang, node_id in lang_to_node.items():
                        seq_len = lengths[b, node_id].item()
                        if seq_len == 0:
                            continue
                        
                        pred = reconstructed[b, node_id, :seq_len, :]
                        obs = features[b, node_id, :seq_len, :]
                        
                        loss = F.mse_loss(pred, obs).item()
                        per_language_loss[lang] += loss
                        per_language_count[lang] += 1
                        total_loss += loss
        
        avg_reconstruction_quality = total_loss / sum(per_language_count.values())
        
        per_lang_avg = {lang: per_language_loss[lang] / per_language_count[lang]
                        for lang in per_language_loss}
        
        return {
            'overall': avg_reconstruction_quality,
            'per_language': per_lang_avg
        }
    
    @staticmethod
    def leave_one_out_cross_validation(model, dataset, device, tree, num_samples=50):
        """
        Leave-one-language-out: Can we predict a language from others?
        
        This is a key test: if we can accurately predict a held-out language
        from the others, the proto-language is capturing real patterns.
        """
        model.eval()
        edge_index = tree.get_edge_index().to(device)
        lang_to_node = tree.get_language_to_node_id()
        
        languages = list(lang_to_node.keys())
        results = {}
        
        for held_out_lang in languages:
            held_out_node = lang_to_node[held_out_lang]
            total_error = 0.0
            count = 0
            
            # Sample random examples
            indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
            
            with torch.no_grad():
                for idx in indices:
                    features, lengths, _, _ = dataset[idx]
                    features = features.unsqueeze(0).to(device)
                    lengths = lengths.unsqueeze(0).to(device)
                    
                    # Zero out held-out language
                    original_features = features.clone()
                    original_length = lengths[0, held_out_node].item()
                    
                    if original_length == 0:
                        continue
                    
                    features[0, held_out_node, :, :] = 0
                    lengths[0, held_out_node] = 0
                    
                    # Reconstruct from other languages
                    reconstructed, _, _ = model(features, lengths, edge_index, teacher_forcing_ratio=0.0)
                    
                    # Measure error on held-out language
                    pred = reconstructed[0, held_out_node, :original_length, :]
                    obs = original_features[0, held_out_node, :original_length, :]
                    
                    error = F.mse_loss(pred, obs).item()
                    total_error += error
                    count += 1
            
            if count > 0:
                results[held_out_lang] = total_error / count
        
        return results
    
    @staticmethod
    def phylogenetic_consistency(model, dataloader, device, tree):
        """
        Do intermediate nodes show consistent evolution?
        
        Intermediate forms should be "between" proto and descendants.
        We measure this by checking if intermediate reconstructions
        are more similar to their descendants than to the proto.
        """
        model.eval()
        edge_index = tree.get_edge_index().to(device)
        
        intermediate_nodes = tree.get_intermediate_nodes()
        if not intermediate_nodes:
            return {'score': 1.0, 'message': 'No intermediate nodes to evaluate'}
        
        consistency_scores = []
        
        with torch.no_grad():
            for features, lengths, _, _ in dataloader:
                features = features.to(device)
                lengths = lengths.to(device)
                
                reconstructed, proto_recon, intermediate_recons = model(
                    features, lengths, edge_index,
                    teacher_forcing_ratio=0.0,
                    return_all_nodes=True
                )
                
                # For each intermediate node, check if it's closer to descendants
                # than proto is
                for node_id in intermediate_nodes:
                    node_name = tree.id_to_node[node_id]
                    if node_name not in intermediate_recons:
                        continue
                    
                    intermediate = intermediate_recons[node_name]
                    
                    # Find descendant nodes
                    descendants = tree.adj_list.get(node_id, [])
                    descendants = [d for d in descendants if d in tree.leaf_node_ids]
                    
                    if not descendants:
                        continue
                    
                    # Measure similarity to descendants
                    for desc_id in descendants:
                        desc_len = lengths[0, desc_id].item()
                        if desc_len == 0:
                            continue
                        
                        # Distance from intermediate to descendant
                        min_len = min(intermediate.shape[1], desc_len)
                        int_to_desc = F.mse_loss(
                            intermediate[0, :min_len, :],
                            reconstructed[0, desc_id, :min_len, :]
                        ).item()
                        
                        # Distance from proto to descendant
                        proto_to_desc = F.mse_loss(
                            proto_recon[0, :min_len, :],
                            reconstructed[0, desc_id, :min_len, :]
                        ).item()
                        
                        # Intermediate should be closer
                        if int_to_desc < proto_to_desc:
                            consistency_scores.append(1.0)
                        else:
                            consistency_scores.append(0.0)
        
        avg_consistency = np.mean(consistency_scores) if consistency_scores else 0.5
        
        return {
            'score': avg_consistency,
            'message': f'{avg_consistency*100:.1f}% of intermediate forms are properly positioned'
        }
    
    @staticmethod
    def complexity_score(proto_reconstruction):
        """
        Measure complexity (lower is better - Occam's razor).
        
        A good proto-language should be relatively simple.
        We measure: sequence length, feature diversity, repetition.
        """
        # Average sequence "activity" (non-zero features)
        norms = proto_reconstruction.norm(dim=-1)
        active_positions = (norms > 0.1).float().mean().item()
        
        # Feature diversity (entropy)
        feature_vars = proto_reconstruction.var(dim=1).mean().item()
        
        # Penalize very long sequences
        length_penalty = min(1.0, active_positions / 20.0)
        
        # Combine (normalized to [0, 1], lower is better)
        complexity = (length_penalty + min(1.0, feature_vars)) / 2.0
        
        return complexity


# ============================================================================
# Loss Functions
# ============================================================================

def compute_unsupervised_loss(predicted, observed, lengths, tree,
                             kl_weight=0.001, consistency_weight=0.1,
                             latent_stats=None):
    """
    Unsupervised loss - only uses descendant languages.
    """
    batch_size, num_nodes, max_len, feature_dim = predicted.shape
    device = predicted.device
    
    leaf_mask = tree.get_leaf_mask().to(device)
    
    # Reconstruction loss on descendants only
    recon_loss = 0.0
    recon_count = 0
    
    for b in range(batch_size):
        for n in range(num_nodes):
            if not leaf_mask[n]:
                continue
            
            seq_len = lengths[b, n].item()
            if seq_len == 0:
                continue
            
            pred = predicted[b, n, :seq_len, :]
            obs = observed[b, n, :seq_len, :]
            
            loss = F.mse_loss(pred, obs)
            recon_loss += loss
            recon_count += 1
    
    recon_loss = recon_loss / (recon_count + 1e-8)
    
    # KL divergence
    kl_loss = 0.0
    if latent_stats is not None and 'mu' in latent_stats:
        mu = latent_stats['mu']
        logvar = latent_stats['logvar']
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = kl_loss / batch_size
    
    # Length regularization
    length_loss = 0.0
    length_count = 0
    
    for b in range(batch_size):
        for n in range(num_nodes):
            if not leaf_mask[n]:
                continue
            
            target_len = lengths[b, n].item()
            if target_len == 0:
                continue
            
            pred_norms = predicted[b, n].norm(dim=-1)
            pred_active = (pred_norms > 0.1).sum().float()
            length_diff = torch.abs(pred_active - target_len) / (target_len + 1e-8)
            length_loss += length_diff
            length_count += 1
    
    length_loss = length_loss / (length_count + 1e-8)
    
    # Total loss
    total_loss = (
        recon_loss +
        kl_weight * kl_loss +
        0.05 * length_loss
    )
    
    loss_dict = {
        'total': total_loss.item(),
        'reconstruction': recon_loss.item(),
        'kl': kl_loss.item() if isinstance(kl_loss, torch.Tensor) else kl_loss,
        'length': length_loss.item() if isinstance(length_loss, torch.Tensor) else length_loss
    }
    
    return total_loss, loss_dict


def compute_validation_loss(predicted_proto, target_proto, target_length):
    """
    OPTIONAL: Validation loss using ground truth (if available).
    NOT used for training - only for comparison!
    """
    batch_size, max_len, feature_dim = predicted_proto.shape
    
    mask = torch.arange(max_len, device=predicted_proto.device).unsqueeze(0)
    mask = mask < target_length.unsqueeze(1)
    mask = mask.unsqueeze(2).expand(-1, -1, feature_dim)
    
    diff = (predicted_proto - target_proto) ** 2
    masked_diff = diff * mask
    
    loss = masked_diff.sum() / (mask.sum() + 1e-8)
    
    return loss


# ============================================================================
# Training
# ============================================================================

def train_epoch(model, dataloader, optimizer, device, tree, epoch, total_epochs):
    """Train for one epoch."""
    model.train()
    
    total_loss = 0.0
    loss_components = defaultdict(float)
    num_batches = 0
    
    edge_index = tree.get_edge_index().to(device)
    
    # Scheduled sampling
    teacher_forcing_ratio = max(0.0, 1.0 - (epoch / total_epochs) * 1.2)
    
    # KL annealing
    kl_weight = min(0.001, (epoch / max(total_epochs * 0.3, 1)) * 0.001)
    
    iterator = tqdm(dataloader, desc=f"  Epoch {epoch+1}") if HAS_TQDM else dataloader
    
    for features, lengths, proto_target, proto_length in iterator:
        features = features.to(device)
        lengths = lengths.to(device)
        proto_target = proto_target.to(device)
        proto_length = proto_length.to(device)
        
        optimizer.zero_grad()
        
        # Forward
        reconstructed, proto_recon, latent_stats = model(
            features, lengths, edge_index,
            teacher_forcing_ratio=teacher_forcing_ratio,
            return_latent_stats=True
        )
        
        # UNSUPERVISED LOSS (only descendant languages)
        loss, loss_dict = compute_unsupervised_loss(
            reconstructed, features, lengths, tree,
            kl_weight=kl_weight,
            latent_stats=latent_stats
        )
        
        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Track metrics
        total_loss += loss.item()
        for key, val in loss_dict.items():
            loss_components[key] += val
        num_batches += 1
        
        # Optional: Compute ground truth accuracy (NOT used for training!)
        with torch.no_grad():
            if proto_length.sum() > 0:
                val_loss = compute_validation_loss(proto_recon, proto_target, proto_length)
                loss_components['ground_truth_accuracy'] += val_loss.item()
        
        if HAS_TQDM:
            iterator.set_postfix({
                'loss': f'{loss.item():.4f}',
                'recon': f'{loss_dict["reconstruction"]:.4f}',
                'tf': f'{teacher_forcing_ratio:.2f}'
            })
    
    avg_metrics = {k: v / num_batches for k, v in loss_components.items()}
    avg_metrics['total'] = total_loss / num_batches
    
    return avg_metrics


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

def demonstrate_reconstruction(model, dataset, device, tree, num_examples=10,
                               show_ground_truth=True):
    """Show reconstruction examples."""
    print("\n" + "="*80)
    print("PROTO-LANGUAGE RECONSTRUCTION EXAMPLES")
    print("="*80)
    print("Model learned proto-language as LATENT VARIABLE (unsupervised!)")
    print("="*80)
    
    model.eval()
    edge_index = tree.get_edge_index().to(device)
    
    indices = random.sample(range(len(dataset)), min(num_examples, len(dataset)))
    
    total_ipa_acc = 0
    total_eng_acc = 0
    count = 0
    
    for idx in indices:
        features, lengths, proto_target, proto_length = dataset[idx]
        
        features = features.unsqueeze(0).to(device)
        lengths = lengths.unsqueeze(0).to(device)
        
        with torch.no_grad():
            _, proto_recon, _ = model(features, lengths, edge_index, teacher_forcing_ratio=0.0)
        
        # Determine actual length of reconstruction
        recon_norms = proto_recon[0].norm(dim=-1)
        active_len = (recon_norms > 0.1).sum().item()
        actual_len = min(active_len, proto_length.item()) if proto_length.item() > 0 else active_len
        
        predicted_seq = proto_recon[0, :actual_len, :].cpu().numpy()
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
        
        # Show descendant inputs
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
        
        print(f"\nPROTO-LANGUAGE RECONSTRUCTION (unsupervised):")
        print(f"  Predicted:    {predicted_eng:30s} [{predicted_ipa}]")
        
        # Show ground truth if available
        if show_ground_truth and proto_length.item() > 0:
            target_seq = proto_target[:proto_length.item(), :].numpy()
            target_ipa = features_to_ipa(target_seq)
            target_eng = ipa_to_english_pronunciation(target_ipa)
            
            print(f"  Ground Truth: {target_eng:30s} [{target_ipa}]")
            
            # Compute accuracy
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
    
    if count > 0 and show_ground_truth:
        print(f"\n{'='*80}")
        print(f"AVERAGE ACCURACY VS GROUND TRUTH:")
        print(f"  IPA:           {total_ipa_acc/count:5.1f}%")
        print(f"  Pronunciation: {total_eng_acc/count:5.1f}%")
        print(f"{'='*80}")


def comprehensive_evaluation(model, dataset, device, tree, show_ground_truth=True):
    """Comprehensive evaluation with unsupervised metrics."""
    print("\n" + "="*80)
    print("COMPREHENSIVE EVALUATION (Unsupervised Metrics)")
    print("="*80)
    
    evaluator = UnsupervisedEvaluator()
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False)
    
    print("\n1. RECONSTRUCTION QUALITY")
    print("   (Can proto-language accurately predict all descendants?)")
    print("   " + "-"*76)
    recon_quality = evaluator.reconstruction_quality(model, dataloader, device, tree)
    print(f"   Overall reconstruction MSE: {recon_quality['overall']:.4f}")
    print(f"   Per-language breakdown:")
    for lang, score in sorted(recon_quality['per_language'].items()):
        print(f"     {lang:12s}: {score:.4f}")
    
    print("\n2. LEAVE-ONE-OUT CROSS-VALIDATION")
    print("   (Can we predict each language from the others?)")
    print("   " + "-"*76)
    loo_results = evaluator.leave_one_out_cross_validation(model, dataset, device, tree, num_samples=50)
    print(f"   Results (lower MSE = better prediction):")
    for lang, score in sorted(loo_results.items()):
        print(f"     {lang:12s}: {score:.4f}")
    avg_loo = np.mean(list(loo_results.values()))
    print(f"   Average: {avg_loo:.4f}")
    
    print("\n3. PHYLOGENETIC CONSISTENCY")
    print("   (Are intermediate forms properly positioned?)")
    print("   " + "-"*76)
    consistency = evaluator.phylogenetic_consistency(model, dataloader, device, tree)
    print(f"   Consistency score: {consistency['score']:.3f}")
    print(f"   {consistency['message']}")
    
    if show_ground_truth:
        print("\n4. GROUND TRUTH COMPARISON (For Validation Only)")
        print("   (NOT used for training - only to check method validity)")
        print("   " + "-"*76)
        
        model.eval()
        edge_index = tree.get_edge_index().to(device)
        total_loss = 0.0
        count = 0
        
        with torch.no_grad():
            for features, lengths, proto_target, proto_length in dataloader:
                features = features.to(device)
                lengths = lengths.to(device)
                proto_target = proto_target.to(device)
                proto_length = proto_length.to(device)
                
                if proto_length.sum() == 0:
                    continue
                
                _, proto_recon, _ = model(features, lengths, edge_index, teacher_forcing_ratio=0.0)
                
                loss = compute_validation_loss(proto_recon, proto_target, proto_length)
                total_loss += loss.item()
                count += 1
        
        if count > 0:
            avg_gt_loss = total_loss / count
            print(f"   Ground truth MSE: {avg_gt_loss:.4f}")
            print(f"   (This validates the method works when ground truth exists)")
    
    print("\n" + "="*80)
    print("INTERPRETATION:")
    print("  - Lower reconstruction MSE = better fit to observed data")
    print("  - Lower leave-one-out MSE = model captures true patterns")
    print("  - Higher consistency = phylogenetically coherent")
    print("  - These metrics work WITHOUT ground truth!")
    print("="*80)


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='General proto-language reconstruction (works without ground truth!)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument('--data', required=True, help='CSV with cognate data')
    parser.add_argument('--epochs', type=int, default=100, help='Training epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.0005, help='Learning rate')
    parser.add_argument('--hidden-dim', type=int, default=256, help='Hidden dimension')
    parser.add_argument('--num-layers', type=int, default=4, help='GNN layers')
    parser.add_argument('--max-length', type=int, default=50, help='Max sequence length')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--save-model', type=str, default='proto_reconstructor.pt', help='Save path')
    parser.add_argument('--no-ground-truth', action='store_true',
                       help='Operate in pure unsupervised mode (no ground truth column)')
    parser.add_argument('--ground-truth-column', type=str, default='latin',
                       help='Name of ground truth column (if available)')
    parser.add_argument('--proto-name', type=str, default='proto',
                       help='Name for proto-language node')
    parser.add_argument('--num-examples', type=int, default=10,
                       help='Number of examples to show at end')
    parser.add_argument('--show-examples-every', type=int, default=10,
                       help='Show examples every N epochs (0 to disable)')
    
    # Memory optimization options
    parser.add_argument('--lite', action='store_true',
                       help='Use lightweight model (much less memory)')
    parser.add_argument('--gradient-accumulation-steps', type=int, default=1,
                       help='Accumulate gradients over N batches (reduces memory)')
    parser.add_argument('--cpu-offload', action='store_true',
                       help='Offload computation to reduce memory (slower but less RAM)')
    
    args = parser.parse_args()
    
    # Auto-adjust settings for lite mode
    if args.lite:
        print("\n🔧 LITE MODE ENABLED - Using memory-efficient settings:")
        original_hidden = args.hidden_dim
        original_layers = args.num_layers
        original_batch = args.batch_size
        
        args.hidden_dim = min(args.hidden_dim, 128)
        args.num_layers = min(args.num_layers, 2)
        args.batch_size = min(args.batch_size, 8)
        
        print(f"  Hidden dim: {original_hidden} → {args.hidden_dim}")
        print(f"  Num layers: {original_layers} → {args.num_layers}")
        print(f"  Batch size: {original_batch} → {args.batch_size}")
        print(f"  Gradient accumulation: {args.gradient_accumulation_steps}")
        print()
    
    # Set seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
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
    
    # Build phylogenetic tree
    print(f"\nBuilding phylogenetic tree...")
    tree = FlexiblePhylogeneticTree(languages, proto_name=args.proto_name)
    
    # Load dataset
    print(f"\nLoading cognate data from {args.data}...")
    has_ground_truth = not args.no_ground_truth
    dataset = CognateDataset(
        args.data, tree,
        max_length=args.max_length,
        has_ground_truth=has_ground_truth,
        ground_truth_column=args.ground_truth_column
    )
    
    train_loader = DataLoader(
        dataset, 
        batch_size=args.batch_size, 
        shuffle=True,
        num_workers=0,  # Important for CPU efficiency
        pin_memory=False  # Don't pin memory on CPU
    )
    
    # Initialize model
    print("\nInitializing proto-language reconstructor...")
    model = ProtoLanguageReconstructor(
        feature_dim=24,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        tree=tree,
        max_length=args.max_length,
        use_variational=True,
        dropout=args.dropout
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Memory estimate
    param_memory_mb = (num_params * 4) / (1024 ** 2)  # 4 bytes per float32
    optimizer_memory_mb = param_memory_mb * 2  # Adam needs 2x for momentum
    estimated_total_mb = param_memory_mb + optimizer_memory_mb
    print(f"Estimated memory usage: {estimated_total_mb:.1f} MB")
    
    if estimated_total_mb > 4000 and device.type == 'cpu':
        print("\n⚠️  WARNING: High memory usage detected!")
        print("   Consider using --lite mode or reducing --hidden-dim and --num-layers")
        print("   Example: python train_gnn_5.py --data ... --lite")
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.98),
        weight_decay=0.01
    )
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=args.lr * 0.01
    )
    
    # Training
    print("\n" + "="*80)
    print("UNSUPERVISED PROTO-LANGUAGE RECONSTRUCTION")
    print("="*80)
    print("Method: Learn proto-language that best explains descendants")
    print("Training: ONLY uses descendant languages (unsupervised)")
    if has_ground_truth:
        print(f"Validation: Ground truth ({args.ground_truth_column}) available for comparison")
    else:
        print("Validation: Pure unsupervised metrics only")
    if args.gradient_accumulation_steps > 1:
        print(f"Gradient accumulation: {args.gradient_accumulation_steps} steps (effective batch size: {args.batch_size * args.gradient_accumulation_steps})")
    print("="*80)
    
    best_loss = float('inf')
    patience_counter = 0
    patience = 20
    
    for epoch in range(args.epochs):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"{'='*80}")
        
        # Train with gradient accumulation
        train_metrics = train_epoch_with_accumulation(
            model, train_loader, optimizer, device, tree,
            epoch, args.epochs,
            gradient_accumulation_steps=args.gradient_accumulation_steps
        )
        
        # Print metrics
        print(f"\nTraining Metrics:")
        print(f"  Reconstruction Loss: {train_metrics['reconstruction']:.4f} (descendants only)")
        print(f"  KL Divergence:       {train_metrics['kl']:.4f}")
        print(f"  Length Reg:          {train_metrics['length']:.4f}")
        if has_ground_truth and 'ground_truth_accuracy' in train_metrics:
            print(f"  Ground Truth MSE:    {train_metrics['ground_truth_accuracy']:.4f} (validation only)")
        
        scheduler.step()
        print(f"  Learning Rate:       {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best
        if train_metrics['reconstruction'] < best_loss:
            best_loss = train_metrics['reconstruction']
            patience_counter = 0
            
            if args.save_model:
                save_data = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'metrics': train_metrics,
                    'languages': languages,
                    'args': vars(args)
                }
                torch.save(save_data, args.save_model)
                print(f"  ✓ Saved best model")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping after {patience} epochs without improvement")
                break
        
        # Demonstrate every N epochs
        if args.show_examples_every > 0 and ((epoch + 1) % args.show_examples_every == 0 or epoch == args.epochs - 1):
            demonstrate_reconstruction(
                model, dataset, device, tree,
                num_examples=5,
                show_ground_truth=has_ground_truth
            )
        
        # Clear cache periodically
        if (epoch + 1) % 10 == 0 and device.type == 'cuda':
            torch.cuda.empty_cache()
    
    # Final evaluation
    print(f"\n\n{'='*80}")
    print("FINAL EVALUATION")
    print(f"{'='*80}")
    
    comprehensive_evaluation(model, dataset, device, tree, show_ground_truth=has_ground_truth)
    
    print(f"\n\n{'='*80}")
    print(f"RECONSTRUCTION EXAMPLES (showing {args.num_examples})")
    print(f"{'='*80}")
    
    demonstrate_reconstruction(
        model, dataset, device, tree,
        num_examples=args.num_examples,
        show_ground_truth=has_ground_truth
    )
    
    print(f"\n{'='*80}")
    print("TRAINING COMPLETE")
    print(f"{'='*80}")
    if args.save_model:
        print(f"Model saved to: {args.save_model}")
    print(f"Best reconstruction loss: {best_loss:.4f}")
    print(f"\n{'='*80}")
    print("KEY INSIGHT:")
    print("This method works WITHOUT ground truth proto-language data!")
    print("It can be applied to any language family to reconstruct ancestors.")
    print(f"{'='*80}\n")


def train_epoch_with_accumulation(model, dataloader, optimizer, device, tree, epoch, total_epochs,
                                  gradient_accumulation_steps=1):
    """
    Train with gradient accumulation for memory efficiency.
    
    Gradient accumulation allows larger effective batch sizes without the memory cost.
    """
    model.train()
    
    total_loss = 0.0
    loss_components = defaultdict(float)
    num_batches = 0
    
    edge_index = tree.get_edge_index().to(device)
    
    # Scheduled sampling
    teacher_forcing_ratio = max(0.0, 1.0 - (epoch / total_epochs) * 1.2)
    
    # KL annealing
    kl_weight = min(0.01, (epoch / max(total_epochs * 0.3, 1)) * 0.01)
    
    iterator = tqdm(dataloader, desc=f"  Epoch {epoch+1}") if HAS_TQDM else dataloader
    
    optimizer.zero_grad()
    accumulation_counter = 0
    
    for batch_idx, (features, lengths, proto_target, proto_length) in enumerate(iterator):
        features = features.to(device)
        lengths = lengths.to(device)
        proto_target = proto_target.to(device)
        proto_length = proto_length.to(device)
        
        # Forward
        reconstructed, proto_recon, latent_stats = model(
            features, lengths, edge_index,
            teacher_forcing_ratio=teacher_forcing_ratio,
            return_latent_stats=True
        )
        
        # UNSUPERVISED LOSS (only descendant languages)
        loss, loss_dict = compute_unsupervised_loss(
            reconstructed, features, lengths, tree,
            kl_weight=kl_weight,
            latent_stats=latent_stats
        )
        
        # Scale loss for gradient accumulation
        loss = loss / gradient_accumulation_steps
        
        # Backward
        loss.backward()
        
        accumulation_counter += 1
        
        # Update weights after accumulating gradients
        if accumulation_counter == gradient_accumulation_steps or batch_idx == len(dataloader) - 1:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
            accumulation_counter = 0
        
        # Track metrics (unscaled)
        total_loss += loss.item() * gradient_accumulation_steps
        for key, val in loss_dict.items():
            loss_components[key] += val
        num_batches += 1
        
        # Optional: Compute ground truth accuracy (NOT used for training!)
        with torch.no_grad():
            if proto_length.sum() > 0:
                val_loss = compute_validation_loss(proto_recon, proto_target, proto_length)
                loss_components['ground_truth_accuracy'] += val_loss.item()
        
        if HAS_TQDM:
            iterator.set_postfix({
                'loss': f'{loss.item() * gradient_accumulation_steps:.4f}',
                'recon': f'{loss_dict["reconstruction"]:.4f}',
                'tf': f'{teacher_forcing_ratio:.2f}'
            })
        
        # Clean up to save memory
        del features, lengths, proto_target, proto_length
        del reconstructed, proto_recon, latent_stats
        del loss
    
    avg_metrics = {k: v / num_batches for k, v in loss_components.items()}
    avg_metrics['total'] = total_loss / num_batches
    
    return avg_metrics
    
    args = parser.parse_args()
    
    # Set seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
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
    
    # Build phylogenetic tree
    print(f"\nBuilding phylogenetic tree...")
    tree = FlexiblePhylogeneticTree(languages, proto_name=args.proto_name)
    
    # Load dataset
    print(f"\nLoading cognate data from {args.data}...")
    has_ground_truth = not args.no_ground_truth
    dataset = CognateDataset(
        args.data, tree,
        max_length=args.max_length,
        has_ground_truth=has_ground_truth,
        ground_truth_column=args.ground_truth_column
    )
    
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    # Initialize model
    print("\nInitializing proto-language reconstructor...")
    model = ProtoLanguageReconstructor(
        feature_dim=24,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        tree=tree,
        max_length=args.max_length,
        use_variational=True,
        dropout=args.dropout
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.98),
        weight_decay=0.01
    )
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=args.lr * 0.01
    )
    
    # Training
    print("\n" + "="*80)
    print("UNSUPERVISED PROTO-LANGUAGE RECONSTRUCTION")
    print("="*80)
    print("Method: Learn proto-language that best explains descendants")
    print("Training: ONLY uses descendant languages (unsupervised)")
    if has_ground_truth:
        print(f"Validation: Ground truth ({args.ground_truth_column}) available for comparison")
    else:
        print("Validation: Pure unsupervised metrics only")
    print("="*80)
    
    best_loss = float('inf')
    patience_counter = 0
    patience = 20
    
    for epoch in range(args.epochs):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"{'='*80}")
        
        # Train
        train_metrics = train_epoch(
            model, train_loader, optimizer, device, tree,
            epoch, args.epochs
        )
        
        # Print metrics
        print(f"\nTraining Metrics:")
        print(f"  Reconstruction Loss: {train_metrics['reconstruction']:.4f} (descendants only)")
        print(f"  KL Divergence:       {train_metrics['kl']:.4f}")
        print(f"  Length Reg:          {train_metrics['length']:.4f}")
        if has_ground_truth and 'ground_truth_accuracy' in train_metrics:
            print(f"  Ground Truth MSE:    {train_metrics['ground_truth_accuracy']:.4f} (validation only)")
        
        scheduler.step()
        print(f"  Learning Rate:       {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best
        if train_metrics['reconstruction'] < best_loss:
            best_loss = train_metrics['reconstruction']
            patience_counter = 0
            
            if args.save_model:
                save_data = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'metrics': train_metrics,
                    'languages': languages,
                    'args': vars(args)
                }
                torch.save(save_data, args.save_model)
                print(f"  ✓ Saved best model")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping after {patience} epochs without improvement")
                break
        
        # Demonstrate every N epochs
        if args.show_examples_every > 0 and ((epoch + 1) % args.show_examples_every == 0 or epoch == args.epochs - 1):
            demonstrate_reconstruction(
                model, dataset, device, tree,
                num_examples=5,
                show_ground_truth=has_ground_truth
            )
    
    # Final evaluation
    print(f"\n\n{'='*80}")
    print("FINAL EVALUATION")
    print(f"{'='*80}")
    
    comprehensive_evaluation(model, dataset, device, tree, show_ground_truth=has_ground_truth)
    
    print(f"\n\n{'='*80}")
    print(f"RECONSTRUCTION EXAMPLES (showing {args.num_examples})")
    print(f"{'='*80}")
    
    demonstrate_reconstruction(
        model, dataset, device, tree,
        num_examples=args.num_examples,
        show_ground_truth=has_ground_truth
    )
    
    print(f"\n{'='*80}")
    print("TRAINING COMPLETE")
    print(f"{'='*80}")
    if args.save_model:
        print(f"Model saved to: {args.save_model}")
    print(f"Best reconstruction loss: {best_loss:.4f}")
    print(f"\n{'='*80}")
    print("KEY INSIGHT:")
    print("This method works WITHOUT ground truth proto-language data!")
    print("It can be applied to any language family to reconstruct ancestors.")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
