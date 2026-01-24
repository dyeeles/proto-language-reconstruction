#!/usr/bin/env python3
"""
UNSUPERVISED PROTO-LANGUAGE RECONSTRUCTION WITH CONSTRAINTS & CURRICULUM

This version adds:
1. Three penalty types to guide learning:
   - Feature distance penalty: Proto should be similar to descendants
   - Decoder complexity penalty: Transformations should be simple
   - Centroid loss: Proto should be near average of descendants

2. Curriculum learning with three metrics:
   - Descendant similarity: Similar descendants = easier
   - Length-based: Shorter words = easier
   - Variance-based: Low variance = easier
   - Combined into weighted difficulty score

Usage:
    python train_gnn_direct_constrained.py \\
        --data features.csv \\
        --epochs 50 \\
        --weight-feature-distance 0.05 \\
        --weight-centroid 0.10 \\
        --curriculum-start-pct 0.2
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
from torch.utils.data import Dataset, DataLoader, Subset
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
        intermediate = []
        for node_id in range(self.num_nodes):
            if node_id != self.PROTO and node_id not in self.leaf_node_ids:
                intermediate.append(node_id)
        return intermediate


# ============================================================================
# Curriculum Learning Helper Functions
# ============================================================================

def compute_pairwise_similarity(cognate_set, tree):
    """Compute average pairwise cosine similarity of descendant forms."""
    descendants = []
    for lang in tree.leaf_languages:
        if lang in cognate_set['descendant']:
            features = cognate_set['descendant'][lang]
            if len(features) > 0:
                # Flatten to 1D vector
                flat = np.array(features).flatten()
                descendants.append(flat)
    
    if len(descendants) < 2:
        return 0.5  # Neutral score
    
    # Pad to same length
    max_len = max(len(d) for d in descendants)
    descendants_padded = []
    for d in descendants:
        padded = np.zeros(max_len)
        padded[:len(d)] = d
        descendants_padded.append(padded)
    
    # Compute pairwise cosine similarities
    total_sim = 0.0
    count = 0
    for i in range(len(descendants_padded)):
        for j in range(i + 1, len(descendants_padded)):
            # Cosine similarity
            d1, d2 = descendants_padded[i], descendants_padded[j]
            norm1, norm2 = np.linalg.norm(d1), np.linalg.norm(d2)
            if norm1 > 0 and norm2 > 0:
                sim = np.dot(d1, d2) / (norm1 * norm2)
                total_sim += sim
                count += 1
    
    return total_sim / count if count > 0 else 0.5


def compute_length_score(cognate_set, tree):
    """Compute normalized length score (shorter = higher score)."""
    lengths = []
    for lang in tree.leaf_languages:
        if lang in cognate_set['descendant']:
            features = cognate_set['descendant'][lang]
            lengths.append(len(features))
    
    if not lengths:
        return 0.5
    
    avg_length = np.mean(lengths)
    # Normalize: 0 length = 1.0, 20+ length = 0.0
    return max(0.0, 1.0 - avg_length / 20.0)


def compute_variance_score(cognate_set, tree):
    """Compute variance score (lower variance = higher score)."""
    # Get all descendant feature vectors
    descendants = []
    max_len = 0
    
    for lang in tree.leaf_languages:
        if lang in cognate_set['descendant']:
            features = cognate_set['descendant'][lang]
            if len(features) > 0:
                descendants.append(features)
                max_len = max(max_len, len(features))
    
    if len(descendants) < 2 or max_len == 0:
        return 0.5
    
    # Compute variance at each position
    variances = []
    for pos in range(max_len):
        position_features = []
        for desc in descendants:
            if pos < len(desc):
                # Each phoneme has 24 features
                position_features.append(desc[pos])
        
        if len(position_features) > 1:
            # Variance across descendants at this position
            position_features = np.array(position_features)
            var = np.var(position_features, axis=0).mean()
            variances.append(var)
    
    if not variances:
        return 0.5
    
    avg_variance = np.mean(variances)
    # Normalize: 0 variance = 1.0, 5+ variance = 0.0
    return max(0.0, 1.0 - avg_variance / 5.0)


def compute_curriculum_scores(dataset, tree, args):
    """
    Compute difficulty score for each cognate set.
    Higher score = easier example.
    
    Combines three metrics:
    - Descendant similarity
    - Length
    - Variance
    """
    print("\n" + "="*80)
    print("COMPUTING CURRICULUM DIFFICULTY SCORES")
    print("="*80)
    
    similarities = []
    length_scores = []
    variance_scores = []
    
    for cognate_set in dataset.cognate_sets:
        sim = compute_pairwise_similarity(cognate_set, tree)
        length = compute_length_score(cognate_set, tree)
        var = compute_variance_score(cognate_set, tree)
        
        similarities.append(sim)
        length_scores.append(length)
        variance_scores.append(var)
    
    similarities = np.array(similarities)
    length_scores = np.array(length_scores)
    variance_scores = np.array(variance_scores)
    
    # Weighted combination
    difficulty_scores = (
        args.curriculum_similarity_weight * similarities +
        args.curriculum_length_weight * length_scores +
        args.curriculum_variance_weight * variance_scores
    )
    
    # Normalize weights
    total_weight = (args.curriculum_similarity_weight + 
                   args.curriculum_length_weight + 
                   args.curriculum_variance_weight)
    if total_weight > 0:
        difficulty_scores = difficulty_scores / total_weight
    
    print(f"\nMetric Statistics:")
    print(f"  Similarity:  min={similarities.min():.3f}, max={similarities.max():.3f}, mean={similarities.mean():.3f}")
    print(f"  Length:      min={length_scores.min():.3f}, max={length_scores.max():.3f}, mean={length_scores.mean():.3f}")
    print(f"  Variance:    min={variance_scores.min():.3f}, max={variance_scores.max():.3f}, mean={variance_scores.mean():.3f}")
    print(f"  Combined:    min={difficulty_scores.min():.3f}, max={difficulty_scores.max():.3f}, mean={difficulty_scores.mean():.3f}")
    print(f"\nCurriculum weights: similarity={args.curriculum_similarity_weight}, " +
          f"length={args.curriculum_length_weight}, variance={args.curriculum_variance_weight}")
    print("="*80)
    
    return difficulty_scores


def get_curriculum_indices(difficulty_scores, epoch, total_epochs, args):
    """
    Get indices of examples to use for current epoch.
    Gradually increases from start_pct to end_pct of dataset.
    """
    # Linear interpolation
    progress = epoch / max(total_epochs - 1, 1)
    current_pct = args.curriculum_start_pct + progress * (args.curriculum_end_pct - args.curriculum_start_pct)
    current_pct = min(1.0, max(0.0, current_pct))
    
    # Number of examples to use
    k = max(1, int(len(difficulty_scores) * current_pct))
    
    # Sort by difficulty (descending - easiest first)
    sorted_indices = np.argsort(difficulty_scores)[::-1]
    
    # Return top k easiest
    selected_indices = sorted_indices[:k]
    
    return selected_indices, current_pct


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


class MultiHeadSelfAttention(nn.Module):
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
# Main Reconstruction Model (DIRECT EMBEDDING VERSION)
# ============================================================================

class ProtoLanguageReconstructorDirect(nn.Module):
    """
    Proto-language reconstruction with DIRECT EMBEDDINGS.
    
    Each cognate set gets its own learnable proto-form embedding.
    No sampling, no KL divergence - just direct optimization.
    """
    
    def __init__(self, num_cognates, feature_dim, hidden_dim, num_layers, tree, 
                 max_length=50, dropout=0.1):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.tree = tree
        self.max_length = max_length
        self.num_cognates = num_cognates
        
        # Direct proto-form embeddings
        self.proto_embeddings = nn.Embedding(num_cognates, hidden_dim)
        nn.init.normal_(self.proto_embeddings.weight, mean=0, std=0.02)
        
        self.diversity_weight = 0.01
        
        # Encoding (for descendants)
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
        
        # Top-down GNN
        self.top_down_gnn = nn.ModuleList([
            EnhancedGNNLayer(hidden_dim, num_heads=4, dropout=dropout)
            for _ in range(num_layers)
        ])
        
        # Decoding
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
        if length == 0:
            return None, None
        
        x = self.input_projection(features[:length])
        x = x.unsqueeze(0)
        x = self.pos_encoder(x)
        
        for layer in self.sequence_encoder:
            x = layer['self_attn'](x)
            x = layer['ff'](x)
        
        x = x.squeeze(0)
        pooled = self.seq2node(x.mean(dim=0))
        
        return x, pooled
    
    def forward(self, features, lengths, edge_index, cognate_ids, 
                teacher_forcing_ratio=0.5):
        """
        Args:
            features: (batch, num_nodes, max_len, feature_dim) - descendant forms
            lengths: (batch, num_nodes)
            edge_index: (2, num_edges)
            cognate_ids: (batch,) - which cognate set each example belongs to
            teacher_forcing_ratio: float
        
        Returns:
            reconstructed: (batch, num_nodes, max_len, feature_dim)
            proto_reconstruction: (batch, max_len, feature_dim)
        """
        batch_size, num_nodes, max_len, _ = features.shape
        device = features.device
        
        # Get proto from direct embedding lookup
        proto_representation = self.proto_embeddings(cognate_ids)  # (batch, hidden_dim)
        
        # Initialize node features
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
        
        # TOP-DOWN PROPAGATION
        root_id = self.tree.get_root_id()
        node_features[:, root_id, :] = proto_representation
        
        # Propagate proto to descendants
        for gnn_layer in self.top_down_gnn:
            node_features = gnn_layer(node_features, edge_index)
        
        # DECODE
        reconstructed_all = []
        
        for n in range(num_nodes):
            context = node_features[:, n, :]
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
        
        return reconstructed, proto_reconstruction
    
    def _decode_autoregressive(self, context, target_seq, teacher_forcing_ratio):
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
    
    def get_diversity_loss(self):
        """
        Encourage proto-embeddings to be diverse.
        """
        embeddings = self.proto_embeddings.weight
        normalized = F.normalize(embeddings, p=2, dim=1)
        similarity_matrix = torch.mm(normalized, normalized.t())
        
        num_cognates = embeddings.shape[0]
        mask = ~torch.eye(num_cognates, device=embeddings.device, dtype=torch.bool)
        
        avg_similarity = similarity_matrix[mask].mean()
        
        return avg_similarity * self.diversity_weight


# ============================================================================
# Loss Functions with Constraints
# ============================================================================

def compute_feature_distance_penalty(proto_reconstruction, observed_features, lengths, tree):
    """
    Penalty 1: Feature Distance
    Proto phonemes should be similar to descendant phonemes.
    """
    batch_size = observed_features.shape[0]
    device = observed_features.device
    leaf_mask = tree.get_leaf_mask().to(device)
    
    total_distance = 0.0
    total_positions = 0
    
    for b in range(batch_size):
        proto_seq = proto_reconstruction[b]  # (max_len, feature_dim)
        
        for node_id in range(tree.num_nodes):
            if not leaf_mask[node_id]:
                continue
            
            desc_len = lengths[b, node_id].item()
            if desc_len == 0:
                continue
            
            desc_seq = observed_features[b, node_id, :desc_len, :]
            
            # Compare position by position
            compare_len = min(desc_len, proto_seq.shape[0])
            
            for pos in range(compare_len):
                proto_phoneme = proto_seq[pos]
                desc_phoneme = desc_seq[pos]
                
                # L1 distance between feature vectors
                distance = torch.sum(torch.abs(proto_phoneme - desc_phoneme))
                total_distance += distance
                total_positions += 1
    
    if total_positions == 0:
        return torch.tensor(0.0, device=device)
    
    return total_distance / total_positions


def compute_decoder_complexity_penalty(model):
    """
    Penalty 2: Decoder Complexity
    Penalize complex GNN transformations (L2 regularization).
    """
    complexity = 0.0
    
    for layer in model.top_down_gnn:
        for param in layer.parameters():
            complexity += torch.sum(param ** 2)
    
    return complexity


def compute_centroid_loss(proto_reconstruction, observed_features, lengths, tree):
    """
    Penalty 3: Centroid Loss
    Proto should be near the average (centroid) of descendants.
    """
    batch_size = observed_features.shape[0]
    device = observed_features.device
    leaf_mask = tree.get_leaf_mask().to(device)
    
    total_loss = 0.0
    total_positions = 0
    
    for b in range(batch_size):
        proto_seq = proto_reconstruction[b]
        
        # Find max length among descendants
        max_desc_len = 0
        for node_id in range(tree.num_nodes):
            if leaf_mask[node_id]:
                desc_len = lengths[b, node_id].item()
                max_desc_len = max(max_desc_len, desc_len)
        
        # For each position, compute centroid and compare to proto
        for pos in range(min(max_desc_len, proto_seq.shape[0])):
            position_phonemes = []
            
            for node_id in range(tree.num_nodes):
                if not leaf_mask[node_id]:
                    continue
                
                desc_len = lengths[b, node_id].item()
                if pos < desc_len:
                    phoneme = observed_features[b, node_id, pos, :]
                    position_phonemes.append(phoneme)
            
            if len(position_phonemes) > 0:
                # Compute centroid (average)
                centroid = torch.mean(torch.stack(position_phonemes), dim=0)
                proto_phoneme = proto_seq[pos]
                
                # MSE between proto and centroid
                loss = torch.sum((proto_phoneme - centroid) ** 2)
                total_loss += loss
                total_positions += 1
    
    if total_positions == 0:
        return torch.tensor(0.0, device=device)
    
    return total_loss / total_positions


def compute_reconstruction_loss(reconstructed, observed, lengths, tree):
    """
    Main reconstruction loss: How well can we reconstruct descendants?
    """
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


def compute_total_loss(model, reconstructed, observed, proto_reconstruction, lengths, tree, args):
    """
    Combined loss with all constraints.
    """
    # 1. Main reconstruction loss
    recon_loss = compute_reconstruction_loss(reconstructed, observed, lengths, tree)
    
    # 2. Feature distance penalty
    feature_distance = compute_feature_distance_penalty(proto_reconstruction, observed, lengths, tree)
    
    # 3. Decoder complexity penalty
    decoder_complexity = compute_decoder_complexity_penalty(model)
    
    # 4. Centroid loss
    centroid_loss_val = compute_centroid_loss(proto_reconstruction, observed, lengths, tree)
    
    # 5. Diversity loss
    diversity_loss = model.get_diversity_loss()
    
    # Combine with weights
    total = (
        recon_loss +
        args.weight_feature_distance * feature_distance +
        args.weight_decoder_complexity * decoder_complexity +
        args.weight_centroid * centroid_loss_val +
        diversity_loss
    )
    
    return total, {
        'reconstruction': recon_loss.item(),
        'feature_distance': feature_distance.item(),
        'feature_distance_weighted': (args.weight_feature_distance * feature_distance).item(),
        'decoder_complexity': decoder_complexity.item(),
        'decoder_complexity_weighted': (args.weight_decoder_complexity * decoder_complexity).item(),
        'centroid': centroid_loss_val.item(),
        'centroid_weighted': (args.weight_centroid * centroid_loss_val).item(),
        'diversity': diversity_loss.item()
    }


def compute_validation_loss(predicted_proto, target_proto, target_length):
    """Validation against ground truth (NOT used for training)."""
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

def train_epoch(model, dataloader, optimizer, device, tree, epoch, total_epochs, args):
    """Train for one epoch."""
    model.train()
    
    total_loss = 0.0
    loss_components = defaultdict(float)
    num_batches = 0
    
    edge_index = tree.get_edge_index().to(device)
    
    # Scheduled sampling
    teacher_forcing_ratio = max(0.5, 1.0 - (epoch / total_epochs) * 0.8)
    
    iterator = tqdm(dataloader, desc=f"  Epoch {epoch+1}") if HAS_TQDM else dataloader
    
    for batch_data in iterator:
        features, lengths, proto_target, proto_length, cognate_ids = batch_data
        
        features = features.to(device)
        lengths = lengths.to(device)
        proto_target = proto_target.to(device)
        proto_length = proto_length.to(device)
        cognate_ids = cognate_ids.to(device)
        
        optimizer.zero_grad()
        
        # Forward
        reconstructed, proto_recon = model(
            features, lengths, edge_index, cognate_ids,
            teacher_forcing_ratio=teacher_forcing_ratio
        )
        
        # Compute total loss with all constraints
        loss, loss_dict = compute_total_loss(
            model, reconstructed, features, proto_recon, lengths, tree, args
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
                loss_components['ground_truth_mse'] += val_loss.item()
        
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
    print("Model learned proto-forms as DIRECT EMBEDDINGS (unsupervised!)")
    print("="*80)
    
    model.eval()
    edge_index = tree.get_edge_index().to(device)
    
    indices = random.sample(range(len(dataset)), min(num_examples, len(dataset)))
    
    total_ipa_acc = 0
    total_eng_acc = 0
    count = 0
    
    for idx in indices:
        features, lengths, proto_target, proto_length, cognate_id = dataset[idx]
        
        features = features.unsqueeze(0).to(device)
        lengths = lengths.unsqueeze(0).to(device)
        cognate_ids = torch.tensor([cognate_id], device=device)
        
        with torch.no_grad():
            _, proto_recon = model(
                features, lengths, edge_index, cognate_ids,
                teacher_forcing_ratio=0.0
            )
        
        # Determine actual length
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


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Proto-language reconstruction with constraints & curriculum')
    
    # Data
    parser.add_argument('--data', type=str, required=True, help='Path to training CSV')
    parser.add_argument('--max-length', type=int, default=50, help='Max sequence length')
    
    # Model
    parser.add_argument('--hidden-dim', type=int, default=256, help='Hidden dimension')
    parser.add_argument('--num-layers', type=int, default=4, help='Number of GNN layers')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    
    # Training
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.0005, help='Learning rate')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    # Constraint weights
    parser.add_argument('--weight-feature-distance', type=float, default=0.05, 
                       help='Weight for feature distance penalty')
    parser.add_argument('--weight-decoder-complexity', type=float, default=0.0001,
                       help='Weight for decoder complexity penalty')
    parser.add_argument('--weight-centroid', type=float, default=0.10,
                       help='Weight for centroid loss')
    
    # Curriculum learning
    parser.add_argument('--curriculum-similarity-weight', type=float, default=0.4,
                       help='Weight for similarity in curriculum score')
    parser.add_argument('--curriculum-length-weight', type=float, default=0.3,
                       help='Weight for length in curriculum score')
    parser.add_argument('--curriculum-variance-weight', type=float, default=0.3,
                       help='Weight for variance in curriculum score')
    parser.add_argument('--curriculum-start-pct', type=float, default=0.2,
                       help='Starting percentage of dataset to use (0.0-1.0)')
    parser.add_argument('--curriculum-end-pct', type=float, default=1.0,
                       help='Ending percentage of dataset to use (0.0-1.0)')
    
    # Evaluation
    parser.add_argument('--show-examples-every', type=int, default=5, help='Show examples every N epochs')
    parser.add_argument('--num-examples', type=int, default=5, help='Number of examples to show')
    
    # Settings
    parser.add_argument('--proto-name', type=str, default='proto', help='Name for proto node')
    parser.add_argument('--ground-truth-column', type=str, default='latin', help='Ground truth column name')
    parser.add_argument('--no-ground-truth', action='store_true', help='Pure unsupervised (no validation)')
    parser.add_argument('--save-model', type=str, default='', help='Path to save model')
    
    # Lite mode
    parser.add_argument('--lite', action='store_true', help='Use lite mode (less memory)')
    
    args = parser.parse_args()
    
    # Adjust for lite mode
    if args.lite:
        print("\n🔧 LITE MODE ENABLED - Using memory-efficient settings:")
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
    
    # Build tree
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
    
    # Compute curriculum scores
    difficulty_scores = compute_curriculum_scores(dataset, tree, args)
    
    # Initialize model
    print("\nInitializing proto-language reconstructor (DIRECT EMBEDDING + CONSTRAINTS)...")
    model = ProtoLanguageReconstructorDirect(
        num_cognates=len(dataset),
        feature_dim=24,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        tree=tree,
        max_length=args.max_length,
        dropout=args.dropout
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {num_params:,}")
    print(f"Trainable parameters: {num_trainable:,}")
    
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
    print("WITH CONSTRAINTS & CURRICULUM LEARNING")
    print("="*80)
    print("Method: Direct embeddings + linguistic constraints + curriculum")
    print("Training: ONLY uses descendant languages (unsupervised)")
    if has_ground_truth:
        print(f"Validation: Ground truth ({args.ground_truth_column}) available for comparison")
    else:
        print("Validation: Pure unsupervised metrics only")
    print("\nActive Constraints:")
    print(f"  Feature distance penalty:    {args.weight_feature_distance}")
    print(f"  Decoder complexity penalty:  {args.weight_decoder_complexity}")
    print(f"  Centroid loss:               {args.weight_centroid}")
    print("\nCurriculum Settings:")
    print(f"  Start with:  {args.curriculum_start_pct*100:.0f}% easiest examples")
    print(f"  End with:    {args.curriculum_end_pct*100:.0f}% of all examples")
    print("="*80)
    
    best_loss = float('inf')
    patience_counter = 0
    patience = 20
    
    for epoch in range(args.epochs):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"{'='*80}")
        
        # Get curriculum subset for this epoch
        curriculum_indices, current_pct = get_curriculum_indices(
            difficulty_scores, epoch, args.epochs, args
        )
        print(f"  Curriculum: Using {len(curriculum_indices)}/{len(dataset)} cognates " +
              f"(top {current_pct*100:.1f}%, easiest)")
        
        # Create dataloader with curriculum subset
        curriculum_subset = Subset(dataset, curriculum_indices)
        train_loader = DataLoader(curriculum_subset, batch_size=args.batch_size, shuffle=True)
        
        # Train
        train_metrics = train_epoch(
            model, train_loader, optimizer, device, tree,
            epoch, args.epochs, args
        )
        
        # Print metrics
        print(f"\nTraining Metrics:")
        print(f"  Reconstruction Loss:     {train_metrics['reconstruction']:.4f} (main objective)")
        print(f"  Feature Distance:        {train_metrics['feature_distance']:.4f} " +
              f"(weighted: {train_metrics['feature_distance_weighted']:.4f})")
        print(f"  Decoder Complexity:      {train_metrics['decoder_complexity']:.2f} " +
              f"(weighted: {train_metrics['decoder_complexity_weighted']:.4f})")
        print(f"  Centroid Loss:           {train_metrics['centroid']:.4f} " +
              f"(weighted: {train_metrics['centroid_weighted']:.4f})")
        print(f"  Diversity Penalty:       {train_metrics['diversity']:.4f}")
        if has_ground_truth and 'ground_truth_mse' in train_metrics:
            print(f"  Ground Truth MSE:        {train_metrics['ground_truth_mse']:.4f} (validation only)")
        
        scheduler.step()
        print(f"  Learning Rate:           {optimizer.param_groups[0]['lr']:.6f}")
        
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
                    'difficulty_scores': difficulty_scores,
                    'args': vars(args)
                }
                torch.save(save_data, args.save_model)
                print(f"  ✓ Saved best model")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping after {patience} epochs without improvement")
                break
        
        # Show examples
        if args.show_examples_every > 0 and ((epoch + 1) % args.show_examples_every == 0 or epoch == args.epochs - 1):
            demonstrate_reconstruction(
                model, dataset, device, tree,
                num_examples=args.num_examples,
                show_ground_truth=has_ground_truth
            )
    
    # Final examples
    print(f"\n\n{'='*80}")
    print(f"FINAL RECONSTRUCTION EXAMPLES (showing {args.num_examples})")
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
    print("KEY FEATURES:")
    print("✓ Direct embeddings (avoids VAE mode collapse)")
    print("✓ Three linguistic constraints (feature distance, decoder complexity, centroid)")
    print("✓ Curriculum learning (similarity + length + variance)")
    print("✓ Fully unsupervised (no ground truth used for training)")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
