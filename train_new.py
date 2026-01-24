#!/usr/bin/env python3
"""
IMPROVED GNN PROTO-LANGUAGE RECONSTRUCTION

Key improvements over v1:
1. Curriculum learning: Gradually reduce centroid weight
2. Feature-wise adjustments: Different phonological features can change at different rates
3. Internal consistency loss: All descendants should be equally well reconstructed
4. Phonological naturalness: Encourage valid sound inventories
5. Better message passing: Learn which descendants are most informative

Usage:
    python train_gnn_improved.py \\
        --data features.csv \\
        --epochs 50 \\
        --curriculum \\
        --weight-consistency 0.1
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


# ============================================================================
# Phylogenetic Tree
# ============================================================================

class FlexiblePhylogeneticTree:
    """Phylogenetic tree for Romance languages."""
    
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
        
        print(f"\n📊 Phylogenetic Tree:")
        print(f"   Root: {self.proto_name}")
        print(f"   Nodes: {self.num_nodes}")
        print(f"   Languages: {', '.join(self.leaf_languages)}")
    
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
        
        print(f"  Loaded {len(self.cognate_sets)} cognate sets")
    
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
# Centroid Computation
# ============================================================================

def compute_centroid(descendant_features, descendant_lengths, tree, max_length):
    """Compute position-by-position centroid."""
    device = descendant_features.device
    leaf_mask = tree.get_leaf_mask().to(device)
    batch_size = descendant_features.shape[0]
    feature_dim = descendant_features.shape[-1]
    
    proto_forms = []
    
    for b in range(batch_size):
        max_len = 0
        for node_id in range(tree.num_nodes):
            if leaf_mask[node_id]:
                max_len = max(max_len, descendant_lengths[b, node_id].item())
        
        max_len = min(max_len, max_length)
        proto_seq = []
        
        for pos in range(max_len):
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
            
            centroid = torch.stack(phonemes).mean(dim=0)
            proto_seq.append(centroid)
        
        if len(proto_seq) < max_length:
            padding = torch.zeros(max_length - len(proto_seq), feature_dim, device=device)
            proto_tensor = torch.cat([torch.stack(proto_seq), padding], dim=0)
        else:
            proto_tensor = torch.stack(proto_seq[:max_length])
        
        proto_forms.append(proto_tensor)
    
    return torch.stack(proto_forms)


# ============================================================================
# Improved Model Components
# ============================================================================

class FeatureWiseAdjuster(nn.Module):
    """
    Feature-wise adjustments: Different phonological features change at different rates.
    Vowel features might change more than consonant features, etc.
    """
    
    def __init__(self, feature_dim, hidden_dim):
        super().__init__()
        
        # Learn importance weights for each feature
        self.feature_importance = nn.Parameter(torch.ones(feature_dim))
        
        # Feature-specific adjustment networks
        self.adjuster = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feature_dim),
            nn.Tanh()
        )
    
    def forward(self, centroid_proto, adjustment_scale=0.2):
        """
        Make feature-wise adjustments with learned importance weights.
        """
        # Compute adjustments
        adjustment = self.adjuster(centroid_proto)
        
        # Scale by feature importance
        importance = torch.sigmoid(self.feature_importance)
        scaled_adjustment = adjustment * importance.unsqueeze(0).unsqueeze(0) * adjustment_scale
        
        return centroid_proto + scaled_adjustment


class AttentionBasedMessagePassing(nn.Module):
    """
    Learn which descendants are most informative via attention.
    Some languages might preserve proto-features better than others.
    """
    
    def __init__(self, feature_dim, hidden_dim, num_heads=4):
        super().__init__()
        
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        self.query = nn.Linear(feature_dim, hidden_dim)
        self.key = nn.Linear(feature_dim, hidden_dim)
        self.value = nn.Linear(feature_dim, hidden_dim)
        
        self.out_proj = nn.Linear(hidden_dim, feature_dim)
        self.norm = nn.LayerNorm(feature_dim)
    
    def forward(self, node_features, edge_index, num_nodes):
        """
        Multi-head attention-based message passing.
        """
        batch_size, _, seq_len, feature_dim = node_features.shape
        
        # Reshape for multi-head attention
        flat_features = node_features.view(batch_size * num_nodes, seq_len, feature_dim)
        
        Q = self.query(flat_features).view(batch_size, num_nodes, seq_len, self.num_heads, self.head_dim)
        K = self.key(flat_features).view(batch_size, num_nodes, seq_len, self.num_heads, self.head_dim)
        V = self.value(flat_features).view(batch_size, num_nodes, seq_len, self.num_heads, self.head_dim)
        
        # Message passing with attention
        updated = []
        for n in range(num_nodes):
            # Find neighbors
            neighbors = []
            for i in range(edge_index.shape[1]):
                src, dst = edge_index[0, i].item(), edge_index[1, i].item()
                if dst == n:
                    neighbors.append(src)
            
            if len(neighbors) == 0:
                updated.append(node_features[:, n, :, :])
                continue
            
            # Compute attention scores
            q = Q[:, n, :, :, :]  # (batch, seq_len, num_heads, head_dim)
            k_neighbors = K[:, neighbors, :, :, :]  # (batch, num_neighbors, seq_len, num_heads, head_dim)
            v_neighbors = V[:, neighbors, :, :, :]
            
            # Attention (simplified - average across sequence)
            q_mean = q.mean(dim=1)  # (batch, num_heads, head_dim)
            k_mean = k_neighbors.mean(dim=2)  # (batch, num_neighbors, num_heads, head_dim)
            
            # Compute attention weights
            scores = torch.einsum('bhd,bnhd->bnh', q_mean, k_mean) / math.sqrt(self.head_dim)
            attn_weights = F.softmax(scores, dim=1)  # (batch, num_neighbors, num_heads)
            
            # Apply attention to values
            attn_weights_expanded = attn_weights.unsqueeze(2).unsqueeze(4)  # (batch, num_neighbors, 1, num_heads, 1)
            v_weighted = (v_neighbors * attn_weights_expanded).sum(dim=1)  # (batch, seq_len, num_heads, head_dim)
            
            # Reshape and project
            v_concat = v_weighted.reshape(batch_size, seq_len, -1)
            out = self.out_proj(v_concat)
            
            # Residual + norm
            updated.append(self.norm(node_features[:, n, :, :] + out))
        
        return torch.stack(updated, dim=1)


class ImprovedEdgeTransform(nn.Module):
    """
    Improved edge transformations with:
    - Residual connections
    - Layer normalization
    - Context awareness
    """
    
    def __init__(self, feature_dim, hidden_dim, num_edges):
        super().__init__()
        
        self.transform_encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.edge_embeddings = nn.Parameter(torch.randn(num_edges, hidden_dim) * 0.1)
        
        self.transform_decoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, feature_dim),
            nn.Tanh()  # Bounded changes
        )
        
        self.scale = nn.Parameter(torch.ones(1) * 0.5)
    
    def forward(self, source_features, edge_id):
        """Transform with learned scaling."""
        encoded = self.transform_encoder(source_features)
        edge_emb = self.edge_embeddings[edge_id].unsqueeze(0).unsqueeze(0)
        edge_emb = edge_emb.expand(source_features.shape[0], source_features.shape[1], -1)
        
        combined = torch.cat([encoded, edge_emb], dim=-1)
        transformation = self.transform_decoder(combined)
        
        # Residual with learned scale
        scale = torch.sigmoid(self.scale)
        return source_features + transformation * scale


# ============================================================================
# Main Model
# ============================================================================

class ImprovedReconstructor(nn.Module):
    """
    Improved proto-language reconstruction with:
    1. Feature-wise adjustments
    2. Attention-based message passing
    3. Better edge transformations
    """
    
    def __init__(self, feature_dim, hidden_dim, tree, max_length, adjustment_scale=0.2):
        super().__init__()
        
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.tree = tree
        self.max_length = max_length
        self.adjustment_scale = adjustment_scale
        
        # Improved components
        self.proto_adjuster = FeatureWiseAdjuster(feature_dim, hidden_dim)
        
        num_edges = len(tree.edges)
        self.edge_transform = ImprovedEdgeTransform(feature_dim, hidden_dim, num_edges)
        
        self.message_passing = AttentionBasedMessagePassing(feature_dim, hidden_dim)
        
        self.edge_to_id = {edge: i for i, edge in enumerate(tree.edges)}
        
        print(f"\n🧠 Improved Model:")
        print(f"   ✓ Feature-wise proto adjustment")
        print(f"   ✓ Attention-based message passing")
        print(f"   ✓ {num_edges} learned edge transformations")
        print(f"   ✓ Residual connections & layer norms")
    
    def forward(self, descendant_features, descendant_lengths, edge_index):
        batch_size = descendant_features.shape[0]
        
        # 1. Compute centroid baseline
        centroid = compute_centroid(
            descendant_features, descendant_lengths, 
            self.tree, self.max_length
        )
        
        # 2. Feature-wise adjustment
        proto_form = self.proto_adjuster(centroid, self.adjustment_scale)
        
        # 3. Initialize node features
        node_features = descendant_features.clone()
        node_features[:, self.tree.get_root_id(), :, :] = proto_form
        
        # 4. Attention-based message passing
        node_features = self.message_passing(node_features, edge_index, self.tree.num_nodes)
        
        # Update proto with aggregated info
        proto_form = node_features[:, self.tree.get_root_id(), :, :]
        
        # 5. Reconstruct descendants
        reconstructed = torch.zeros_like(descendant_features)
        
        for parent, child in self.tree.edges:
            edge_id = self.edge_to_id[(parent, child)]
            parent_feat = node_features[:, parent, :, :]
            child_reconstructed = self.edge_transform(parent_feat, edge_id)
            reconstructed[:, child, :, :] = child_reconstructed
        
        reconstructed[:, self.tree.get_root_id(), :, :] = proto_form
        
        return reconstructed, proto_form, centroid


# ============================================================================
# Improved Loss Functions
# ============================================================================

def reconstruction_loss(predicted, target, lengths, tree):
    """Standard reconstruction loss."""
    leaf_mask = tree.get_leaf_mask().to(predicted.device)
    batch_size = predicted.shape[0]
    
    total_loss = 0
    total_count = 0
    
    for b in range(batch_size):
        for node_id in range(tree.num_nodes):
            if not leaf_mask[node_id]:
                continue
            
            length = lengths[b, node_id].item()
            if length == 0:
                continue
            
            pred = predicted[b, node_id, :length, :]
            tgt = target[b, node_id, :length, :]
            
            loss = F.mse_loss(pred, tgt, reduction='sum')
            total_loss += loss
            total_count += length
    
    return total_loss / max(total_count, 1)


def internal_consistency_loss(predicted, target, lengths, tree):
    """
    NEW: Internal consistency - all descendants should be equally well reconstructed.
    Penalize if some languages are predicted much better than others.
    """
    leaf_mask = tree.get_leaf_mask().to(predicted.device)
    batch_size = predicted.shape[0]
    
    per_language_losses = []
    
    for b in range(batch_size):
        lang_losses = []
        for node_id in range(tree.num_nodes):
            if not leaf_mask[node_id]:
                continue
            
            length = lengths[b, node_id].item()
            if length == 0:
                continue
            
            pred = predicted[b, node_id, :length, :]
            tgt = target[b, node_id, :length, :]
            
            loss = F.mse_loss(pred, tgt, reduction='mean')
            lang_losses.append(loss)
        
        if len(lang_losses) > 1:
            # Variance of per-language losses (want them all equal)
            per_language_losses.append(torch.stack(lang_losses).var())
    
    if len(per_language_losses) == 0:
        return torch.tensor(0.0, device=predicted.device)
    
    return torch.stack(per_language_losses).mean()


def phonological_naturalness(proto_form, feature_dim=24):
    """
    NEW: Encourage phonologically natural sound inventories.
    Most languages have similar distributions of vowels/consonants.
    """
    batch_size, seq_len, _ = proto_form.shape
    
    # Count feature activations
    feature_activations = proto_form.abs().mean(dim=[0, 1])  # (feature_dim,)
    
    # Encourage balanced feature usage (not all 0 or all 1)
    balance_loss = (feature_activations - 0.5).pow(2).mean()
    
    # Encourage sparsity (most features should be near 0, 1, or -1)
    sparsity_loss = (proto_form.abs() - 1).pow(2).mean()
    
    return balance_loss + sparsity_loss * 0.1


def centroid_regularization(proto_form, centroid, curriculum_weight=1.0):
    """Curriculum-weighted centroid regularization."""
    return F.mse_loss(proto_form, centroid) * curriculum_weight


def transformation_simplicity(model):
    """Prefer simpler edge transformations."""
    return torch.mean(model.edge_transform.edge_embeddings ** 2)


def validation_loss(proto_pred, proto_target, proto_length):
    """Validation against ground truth (not used in training)."""
    if proto_length.sum() == 0:
        return torch.tensor(0.0)
    
    batch_size = proto_pred.shape[0]
    total_loss = 0
    count = 0
    
    for b in range(batch_size):
        length = proto_length[b].item()
        if length > 0:
            pred = proto_pred[b, :length, :]
            tgt = proto_target[b, :length, :]
            loss = F.mse_loss(pred, tgt)
            total_loss += loss.item()
            count += 1
    
    return total_loss / max(count, 1)


# ============================================================================
# Training with Curriculum
# ============================================================================

def train_epoch(model, dataloader, optimizer, device, tree, args, epoch):
    """Train for one epoch with curriculum."""
    model.train()
    
    # Curriculum: Gradually reduce centroid weight
    if args.curriculum:
        progress = epoch / args.epochs
        curriculum_weight = args.weight_centroid * (1 - progress * 0.8)  # Reduce to 20% of original
        curriculum_weight = max(curriculum_weight, args.weight_centroid * 0.2)
    else:
        curriculum_weight = args.weight_centroid
    
    total_recon = 0
    total_consist = 0
    total_phono = 0
    total_centroid = 0
    total_simple = 0
    total_val = 0
    num_batches = 0
    
    edge_index = tree.get_edge_index().to(device)
    
    iterator = tqdm(dataloader, desc="  Training") if HAS_TQDM else dataloader
    
    for features, lengths, proto_target, proto_length, _ in iterator:
        features = features.to(device)
        lengths = lengths.to(device)
        proto_target = proto_target.to(device)
        proto_length = proto_length.to(device)
        
        optimizer.zero_grad()
        
        # Forward
        reconstructed, proto_pred, centroid = model(features, lengths, edge_index)
        
        # Losses
        loss_recon = reconstruction_loss(reconstructed, features, lengths, tree)
        loss_consist = internal_consistency_loss(reconstructed, features, lengths, tree)
        loss_phono = phonological_naturalness(proto_pred)
        loss_centroid = centroid_regularization(proto_pred, centroid, curriculum_weight)
        loss_simple = transformation_simplicity(model)
        
        # Total loss
        loss = (loss_recon + 
                args.weight_consistency * loss_consist +
                args.weight_phonological * loss_phono +
                loss_centroid + 
                args.weight_simplicity * loss_simple)
        
        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_recon += loss_recon.item()
        total_consist += loss_consist.item()
        total_phono += loss_phono.item()
        total_centroid += loss_centroid.item()
        total_simple += loss_simple.item()
        num_batches += 1
        
        # Validation
        with torch.no_grad():
            val = validation_loss(proto_pred, proto_target, proto_length)
            total_val += val
        
        if HAS_TQDM:
            iterator.set_postfix({
                'recon': f'{loss_recon.item():.4f}',
                'cent_w': f'{curriculum_weight:.3f}'
            })
    
    return {
        'reconstruction': total_recon / num_batches,
        'consistency': total_consist / num_batches,
        'phonological': total_phono / num_batches,
        'centroid': total_centroid / num_batches,
        'simplicity': total_simple / num_batches,
        'validation': total_val / num_batches,
        'curriculum_weight': curriculum_weight
    }


# ============================================================================
# IPA Conversion (same as before)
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


def ipa_to_english(ipa_text):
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

def demonstrate(model, dataset, device, tree, num_examples=5):
    """Show reconstruction examples."""
    print("\n" + "="*80)
    print("RECONSTRUCTION EXAMPLES")
    print("="*80)
    
    model.eval()
    edge_index = tree.get_edge_index().to(device)
    
    indices = random.sample(range(len(dataset)), min(num_examples, len(dataset)))
    
    total_acc = 0
    count = 0
    
    for idx in indices:
        features, lengths, proto_target, proto_length, _ = dataset[idx]
        features = features.unsqueeze(0).to(device)
        lengths = lengths.unsqueeze(0).to(device)
        
        with torch.no_grad():
            _, proto_pred, centroid = model(features, lengths, edge_index)
        
        proto_pred = proto_pred.squeeze(0).cpu()
        centroid = centroid.squeeze(0).cpu()
        
        proto_len = 0
        for i in range(proto_pred.shape[0]):
            if proto_pred[i].abs().sum() > 0.1:
                proto_len = i + 1
        
        if proto_len == 0:
            continue
        
        pred_ipa = features_to_ipa(proto_pred[:proto_len].numpy())
        pred_eng = ipa_to_english(pred_ipa)
        
        cent_ipa = features_to_ipa(centroid[:proto_len].numpy())
        cent_eng = ipa_to_english(cent_ipa)
        
        print(f"\nCognate: {dataset.english_glosses[idx]}")
        print(f"\n  DESCENDANTS:")
        
        lang_to_node = tree.get_language_to_node_id()
        for lang, node_id in sorted(lang_to_node.items()):
            lang_len = lengths[0, node_id].item()
            if lang_len > 0:
                lang_feat = features[0, node_id, :lang_len, :].cpu().numpy()
                lang_ipa = features_to_ipa(lang_feat)
                lang_eng = ipa_to_english(lang_ipa)
                print(f"    {lang:12s}: {lang_eng:30s} [{lang_ipa}]")
        
        print(f"\n  PROTO RECONSTRUCTION:")
        print(f"    Centroid:     {cent_eng:30s}")
        print(f"    Learned:      {pred_eng:30s}")
        
        if proto_length.item() > 0:
            target_ipa = features_to_ipa(proto_target[:proto_length].numpy())
            target_eng = ipa_to_english(target_ipa)
            print(f"    Ground truth: {target_eng:30s}")
            
            if len(pred_ipa) > 0 and len(target_ipa) > 0:
                matches = sum(1 for p, t in zip(pred_ipa, target_ipa) if p == t)
                acc = matches / max(len(pred_ipa), len(target_ipa)) * 100
                print(f"    → Accuracy: {acc:.1f}%")
                
                total_acc += acc
                count += 1
    
    if count > 0:
        print(f"\n{'='*80}")
        print(f"AVERAGE ACCURACY: {total_acc/count:.1f}%")
        print(f"{'='*80}")


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    
    # Data
    parser.add_argument('--data', type=str, required=True)
    parser.add_argument('--max-length', type=int, default=20)
    
    # Model
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--adjustment-scale', type=float, default=0.2)
    
    # Loss weights
    parser.add_argument('--weight-centroid', type=float, default=0.1)
    parser.add_argument('--weight-consistency', type=float, default=0.1)
    parser.add_argument('--weight-phonological', type=float, default=0.05)
    parser.add_argument('--weight-simplicity', type=float, default=0.01)
    
    # Curriculum
    parser.add_argument('--curriculum', action='store_true', help='Use curriculum learning')
    
    # Training
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    
    # Evaluation
    parser.add_argument('--show-every', type=int, default=10)
    parser.add_argument('--num-examples', type=int, default=5)
    
    # Settings
    parser.add_argument('--proto-name', type=str, default='proto')
    parser.add_argument('--ground-truth-column', type=str, default='latin')
    parser.add_argument('--save-model', type=str, default='')
    
    args = parser.parse_args()
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Device: {device}")
    
    # Load data
    print("\n📚 Loading data...")
    import sys
    csv.field_size_limit(sys.maxsize)
    
    with open(args.data, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        excluded = ['concept', 'english', args.ground_truth_column]
        languages = [f for f in fieldnames if f not in excluded]
    
    print(f"   Found {len(languages)} languages")
    
    tree = FlexiblePhylogeneticTree(languages, proto_name=args.proto_name)
    
    dataset = CognateDataset(
        args.data, tree,
        max_length=args.max_length,
        has_ground_truth=True,
        ground_truth_column=args.ground_truth_column
    )
    
    train_loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    # Model
    model = ImprovedReconstructor(
        feature_dim=24,
        hidden_dim=args.hidden_dim,
        tree=tree,
        max_length=args.max_length,
        adjustment_scale=args.adjustment_scale
    ).to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"   Parameters: {num_params:,}")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.1
    )
    
    # Training
    print("\n" + "="*80)
    print("IMPROVED PROTO-LANGUAGE RECONSTRUCTION")
    print("="*80)
    print(f"Features:")
    print(f"  ✓ Feature-wise adjustments")
    print(f"  ✓ Attention-based message passing")
    print(f"  ✓ Internal consistency loss")
    print(f"  ✓ Phonological naturalness")
    if args.curriculum:
        print(f"  ✓ Curriculum learning (centroid weight: {args.weight_centroid} → {args.weight_centroid*0.2:.3f})")
    print("="*80)
    
    best_recon = float('inf')
    
    for epoch in range(args.epochs):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"{'='*80}")
        
        metrics = train_epoch(model, train_loader, optimizer, device, tree, args, epoch)
        
        print(f"\n  Reconstruction:  {metrics['reconstruction']:.4f}")
        print(f"  Consistency:     {metrics['consistency']:.4f}")
        print(f"  Phonological:    {metrics['phonological']:.4f}")
        print(f"  Centroid (×{metrics['curriculum_weight']:.3f}): {metrics['centroid']:.4f}")
        print(f"  Simplicity:      {metrics['simplicity']:.4f}")
        print(f"  Validation:      {metrics['validation']:.4f}")
        print(f"  LR:              {optimizer.param_groups[0]['lr']:.6f}")
        
        scheduler.step()
        
        if metrics['reconstruction'] < best_recon:
            best_recon = metrics['reconstruction']
            if args.save_model:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'metrics': metrics,
                    'args': vars(args)
                }, args.save_model)
                print(f"  ✓ Best model saved")
        
        if args.show_every > 0 and ((epoch + 1) % args.show_every == 0 or epoch == args.epochs - 1):
            demonstrate(model, dataset, device, tree, args.num_examples)
    
    print(f"\n\n{'='*80}")
    print("FINAL RESULTS")
    print(f"{'='*80}")
    demonstrate(model, dataset, device, tree, args.num_examples)
    
    print(f"\n{'='*80}")
    print("TRAINING COMPLETE")
    print(f"{'='*80}")
    if args.save_model:
        print(f"Model saved to: {args.save_model}")
    print(f"Best reconstruction loss: {best_recon:.4f}")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
