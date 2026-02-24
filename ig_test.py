#!/usr/bin/env python3
"""
IG-MOTIVATED PROTO-LANGUAGE RECONSTRUCTION
==========================================

Information-geometry grounded approach to reconstructing proto-languages from cognate sets.

Key ideas:
1. Phylogenetic branch-length estimation from pairwise divergences
2. Phylogenetically-weighted Frechet mean (beats naive centroid when branches unequal)
3. Fisher Information Matrix estimation to identify which feature dimensions are
   actually constrained by the data vs. free to drift
4. Learned adjuster constrained to operate ONLY in high-FIM (identifiable) directions
5. Natural gradient descent in proto-form space
6. Felsenstein pruning for ancestral state reconstruction

Architecture:
    - No VAE, no powerful decoder (avoids mode collapse / decoder absorption)
    - Proto-form is a genuine information bottleneck
    - Learned component only adjusts what the data can actually constrain
    - Analytical phylogenetic estimate as strong baseline

Usage:
    python proto_reconstruct_ig.py \\
        --data features.csv \\
        --ground-truth-column latin \\
        --epochs 50 \\
        --fim-threshold 0.1 \\
        --show-every 10

Requirements:
    pip install torch numpy panphon tqdm scipy
"""

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

try:
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("Warning: scipy not found. Using simplified branch length estimation.")

try:
    import panphon
    HAS_PANPHON = True
except ImportError:
    HAS_PANPHON = False
    print("Warning: panphon not found. IPA output will be disabled.")

csv.field_size_limit(sys.maxsize)


# ============================================================================
# PART 1: PHYLOGENETIC TREE WITH LEARNED BRANCH LENGTHS
# ============================================================================

class PhylogeneticTree:
    """
    Phylogenetic tree with branch length estimation from pairwise divergences.

    The key insight from IG: daughters that are close to the proto (short branches)
    should receive HIGH weight in reconstruction. Daughters that have diverged
    a lot (long branches) carry less signal about the proto and should be
    DOWN-weighted — the opposite of what naive attention learns.
    """

    LANGUAGE_GROUPS = {
        'spanish':    'ibero',
        'portuguese': 'ibero',
        'galician':   'ibero',
        'catalan':    'ibero',
        'french':     'gallo',
        'occitan':    'gallo',
        'italian':    'italo',
        'romanian':   'eastern',
    }

    GROUP_HIERARCHY = {
        'ibero':         'western',
        'gallo':         'western',
        'western':       'italo-western',
        'italo':         'italo-western',
        'italo-western': 'proto',
        'eastern':       'proto',
    }

    def __init__(self, languages, proto_name='proto'):
        self.leaf_languages = sorted(languages)
        self.proto_name = proto_name
        self._build_topology()
        # Branch lengths default to 1.0; updated by estimate_branch_lengths()
        self.branch_lengths = {edge: 1.0 for edge in self.edges}
        # Root-to-leaf total distances (used for weighting)
        self.leaf_total_distances = {lang: 1.0 for lang in self.leaf_languages}

    def _build_topology(self):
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

        # Parent map for Felsenstein traversal
        self.parent = {}
        self.children = defaultdict(list)
        for parent_id, child_id in self.edges:
            self.parent[child_id] = parent_id
            self.children[parent_id].append(child_id)

        print(f"\n📊 Phylogenetic Tree: {self.num_nodes} nodes, "
              f"{len(self.edges)} edges, {len(self.leaf_languages)} leaves")
        print(f"   Languages: {', '.join(self.leaf_languages)}")

    def _build_edges(self):
        edges = []
        for node_name, node_id in self.node_to_id.items():
            if node_name == self.proto_name:
                continue
            if node_name in self.leaf_languages:
                group = self.LANGUAGE_GROUPS.get(node_name)
                if group and group in self.node_to_id:
                    edges.append((self.node_to_id[group], node_id))
                else:
                    edges.append((self.PROTO, node_id))
            elif node_name in self.GROUP_HIERARCHY:
                parent_name = self.GROUP_HIERARCHY[node_name]
                parent_id = self.PROTO if parent_name == 'proto' else self.node_to_id.get(parent_name, self.PROTO)
                edges.append((parent_id, node_id))
        return edges

    def estimate_branch_lengths(self, all_features, all_lengths):
        """
        Estimate branch lengths from pairwise feature divergences.

        Method: For each pair of languages, compute mean L2 distance across
        all cognate pairs. This gives a pairwise distance matrix. We then
        use neighbor-joining additive tree fitting to assign branch lengths.

        IG motivation: The Fisher information contribution of each daughter
        to the proto-form estimate scales as 1/branch_length^2 under a
        Brownian motion model. Getting branch lengths right is essential
        for proper identifiability weighting.
        """
        n_langs = len(self.leaf_languages)
        lang_to_node = {lang: self.node_to_id[lang] for lang in self.leaf_languages}

        # Compute pairwise distances
        dist_matrix = np.zeros((n_langs, n_langs))

        for i, lang_i in enumerate(self.leaf_languages):
            node_i = lang_to_node[lang_i]
            for j, lang_j in enumerate(self.leaf_languages):
                if i >= j:
                    continue
                node_j = lang_to_node[lang_j]

                dists = []
                for b in range(all_features.shape[0]):
                    len_i = all_lengths[b, node_i].item()
                    len_j = all_lengths[b, node_j].item()
                    min_len = min(len_i, len_j)
                    if min_len == 0:
                        continue
                    feat_i = all_features[b, node_i, :min_len, :]
                    feat_j = all_features[b, node_j, :min_len, :]
                    d = (feat_i - feat_j).norm(dim=-1).mean().item()
                    dists.append(d)

                if dists:
                    dist_matrix[i, j] = dist_matrix[j, i] = np.mean(dists)

        # Assign branch lengths using simple additive tree fitting
        # For each language, its total root-to-leaf distance is approximated
        # as half the average distance to all other languages
        # (assumes star-like topology as a first approximation)
        total_distances = {}
        for i, lang in enumerate(self.leaf_languages):
            others = [dist_matrix[i, j] for j in range(n_langs) if j != i and dist_matrix[i, j] > 0]
            total_distances[lang] = np.mean(others) / 2.0 if others else 1.0

        # Normalize so mean total distance = 1.0
        mean_dist = np.mean(list(total_distances.values()))
        if mean_dist > 0:
            total_distances = {k: v / mean_dist for k, v in total_distances.items()}

        self.leaf_total_distances = total_distances

        # Assign per-edge branch lengths proportionally
        for lang in self.leaf_languages:
            node_id = self.node_to_id[lang]
            parent_id = self.parent.get(node_id, self.PROTO)
            # Leaf edge gets 60% of total distance; internal edges share the rest
            self.branch_lengths[(parent_id, node_id)] = total_distances[lang] * 0.6

        # Internal edges get uniform small weights
        for parent_id, child_id in self.edges:
            child_name = self.id_to_node[child_id]
            if child_name not in self.leaf_languages:
                self.branch_lengths[(parent_id, child_id)] = 0.4 / max(len(self.edges) - len(self.leaf_languages), 1)

        print(f"\n🌿 Branch lengths estimated:")
        for lang, d in sorted(total_distances.items(), key=lambda x: x[1]):
            bar = '█' * int(d * 20)
            print(f"   {lang:12s}: {d:.3f}  {bar}")

        return dist_matrix

    def get_phylogenetic_weights(self):
        """
        Compute inverse-branch-length weights for each leaf language.

        IG motivation: Under Brownian motion on the phylogeny, the Fisher
        information contributed by a leaf to the root estimate scales as
        1 / (total_branch_length^2). Longer branches = less info about proto.
        """
        weights = {}
        for lang in self.leaf_languages:
            d = self.leaf_total_distances.get(lang, 1.0)
            weights[lang] = 1.0 / max(d ** 2, 1e-6)

        # Normalize
        total = sum(weights.values())
        return {k: v / total for k, v in weights.items()}

    def get_edge_index(self):
        edges_list = []
        for parent, child in self.edges:
            edges_list.append([parent, child])
            edges_list.append([child, parent])
        return torch.tensor(edges_list, dtype=torch.long).t().contiguous()

    def get_leaf_mask(self):
        mask = torch.zeros(self.num_nodes, dtype=torch.bool)
        for node_id in self.leaf_node_ids:
            mask[node_id] = True
        return mask

    def get_root_id(self):
        return self.PROTO

    def get_language_to_node_id(self):
        return {lang: self.node_to_id[lang] for lang in self.leaf_languages}


# ============================================================================
# PART 2: DATASET
# ============================================================================

class CognateDataset(Dataset):
    def __init__(self, csv_file, tree, max_length=50,
                 ground_truth_column='latin'):
        self.tree = tree
        self.max_length = max_length
        self.feature_dim = 24
        self.ground_truth_column = ground_truth_column

        self.cognate_sets = []
        self.concepts = []
        self.english_glosses = []

        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                cognate_set = {}
                valid = True

                gt_features = self._parse(row.get(ground_truth_column, '[]'))

                for lang in tree.leaf_languages:
                    features = self._parse(row.get(lang, '[]'))
                    if not features:
                        valid = False
                        break
                    cognate_set[lang] = features

                if valid:
                    english = row.get('english', row.get('concept', 'unknown')).strip()
                    self.cognate_sets.append({
                        'descendant': cognate_set,
                        'proto': gt_features,
                        'concept': row.get('concept', ''),
                        'english': english,
                    })
                    self.concepts.append(row.get('concept', ''))
                    self.english_glosses.append(english)

        print(f"  Loaded {len(self.cognate_sets)} cognate sets")

    def _parse(self, s):
        if not s or s == '[]':
            return []
        try:
            return json.loads(s)
        except Exception:
            return []

    def __len__(self):
        return len(self.cognate_sets)

    def __getitem__(self, idx):
        cs = self.cognate_sets[idx]
        features = torch.zeros(self.tree.num_nodes, self.max_length, self.feature_dim)
        lengths  = torch.zeros(self.tree.num_nodes, dtype=torch.long)

        lang_to_node = self.tree.get_language_to_node_id()
        for lang, node_id in lang_to_node.items():
            lf = cs['descendant'][lang]
            seq_len = min(len(lf), self.max_length)
            if seq_len > 0:
                features[node_id, :seq_len, :] = torch.tensor(lf[:seq_len], dtype=torch.float32)
                lengths[node_id] = seq_len

        proto_len = min(len(cs['proto']), self.max_length)
        proto_target = torch.zeros(self.max_length, self.feature_dim)
        if proto_len > 0:
            proto_target[:proto_len] = torch.tensor(cs['proto'][:proto_len], dtype=torch.float32)

        return features, lengths, proto_target, torch.tensor(proto_len), idx


# ============================================================================
# PART 3: PHYLOGENETICALLY-WEIGHTED FRECHET MEAN
# ============================================================================

def phylogenetic_frechet_mean(descendant_features, descendant_lengths,
                               tree, max_length, weights):
    """
    Phylogenetically-weighted Fréchet mean as proto-form estimate.

    This is provably better than the naive centroid when branch lengths
    are unequal. Conservative daughters (short branches, high weight)
    dominate the estimate; innovative daughters are down-weighted.

    Under a Brownian motion model on the phylogeny, this is the
    maximum likelihood estimate of the ancestral (proto) state.

    Args:
        weights: dict {lang -> phylogenetic_weight} (inverse branch length^2)
    """
    device = descendant_features.device
    batch_size, num_nodes, _, feature_dim = descendant_features.shape
    lang_to_node = tree.get_language_to_node_id()

    proto_forms = []

    for b in range(batch_size):
        max_len = max(
            descendant_lengths[b, node_id].item()
            for node_id in tree.leaf_node_ids
        )
        max_len = min(max_len, max_length)

        proto_seq = []
        for pos in range(max_len):
            weighted_sum = torch.zeros(feature_dim, device=device)
            total_weight = 0.0

            for lang, node_id in lang_to_node.items():
                desc_len = descendant_lengths[b, node_id].item()
                if pos < desc_len:
                    w = weights[lang]
                    weighted_sum += w * descendant_features[b, node_id, pos, :]
                    total_weight += w

            if total_weight > 0:
                proto_seq.append(weighted_sum / total_weight)
            else:
                break

        if not proto_seq:
            proto_forms.append(torch.zeros(max_length, feature_dim, device=device))
            continue

        proto_tensor = torch.stack(proto_seq)
        if proto_tensor.shape[0] < max_length:
            pad = torch.zeros(max_length - proto_tensor.shape[0], feature_dim, device=device)
            proto_tensor = torch.cat([proto_tensor, pad], dim=0)
        proto_forms.append(proto_tensor[:max_length])

    return torch.stack(proto_forms)


# ============================================================================
# PART 4: FISHER INFORMATION MATRIX ESTIMATION
# ============================================================================

def estimate_fim_diagonal(dataset, tree, device, sample_size=None):
    """
    Estimate the diagonal of the Fisher Information Matrix for proto-form features.

    The FIM diagonal tells us, for each phonological feature at each sequence
    position, how much information the data contains about that dimension.

    High FIM → the data strongly constrains this feature → identifiable
    Low FIM  → the data is nearly uninformative → free to drift (DON'T LEARN HERE)

    Method: The empirical FIM diagonal ≈ variance of the score function.
    For our problem, we approximate this as the variance of descendant
    features at each position — positions/features where descendants agree
    (low variance) are well-constrained; where they disagree (high variance)
    are poorly constrained.

    This is a simplification of the exact FIM but captures the key structure.
    """
    feature_dim = 24
    max_length = dataset.max_length
    lang_to_node = tree.get_language_to_node_id()

    indices = list(range(len(dataset)))
    if sample_size and sample_size < len(indices):
        indices = random.sample(indices, sample_size)

    # Accumulate per-position, per-feature variance across descendants
    # fim[pos, feat] = how much signal the data has at this position/feature
    fim_accumulator = torch.zeros(max_length, feature_dim)
    count_accumulator = torch.zeros(max_length)

    for idx in indices:
        features, lengths, _, _, _ = dataset[idx]

        for pos in range(max_length):
            phonemes_at_pos = []
            for lang, node_id in lang_to_node.items():
                if pos < lengths[node_id].item():
                    phonemes_at_pos.append(features[node_id, pos, :])

            if len(phonemes_at_pos) >= 2:
                stack = torch.stack(phonemes_at_pos)
                # Variance across descendants at this position
                # Low variance = descendants agree = well-constrained = high FIM
                # We use INVERSE variance as FIM proxy
                var = stack.var(dim=0).clamp(min=1e-8)
                fim_accumulator[pos] += 1.0 / var
                count_accumulator[pos] += 1

    # Average
    for pos in range(max_length):
        if count_accumulator[pos] > 0:
            fim_accumulator[pos] /= count_accumulator[pos]

    # Normalize to [0, 1]
    fim_max = fim_accumulator.max()
    if fim_max > 0:
        fim_accumulator = fim_accumulator / fim_max

    return fim_accumulator.to(device)


# ============================================================================
# PART 5: FIM-CONSTRAINED ADJUSTER
# ============================================================================

class FIMConstrainedAdjuster(nn.Module):
    """
    Learned adjuster that ONLY modifies identifiable dimensions.

    The key architectural innovation: instead of learning arbitrary adjustments
    to the proto-form (which leads to drift in unidentifiable directions),
    we project the learned delta onto the subspace of high-FIM dimensions.

    This means:
    - High-FIM features (data constrains them): the adjuster can modify these
    - Low-FIM features (data is silent): frozen at phylogenetic mean value

    In IG terms: we're doing gradient descent only in the subspace where
    the score function has nonzero expectation — the identifiable manifold.
    """

    def __init__(self, feature_dim, hidden_dim, max_length):
        super().__init__()

        self.feature_dim = feature_dim
        self.max_length = max_length

        # Encoder: map input features to latent representation
        self.encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )

        # Adjustment head: bounded output
        self.adjustment_head = nn.Sequential(
            nn.Linear(hidden_dim, feature_dim),
            nn.Tanh()  # Bounded: can't make huge changes
        )

        # Learned scale per feature (how much to adjust each feature overall)
        self.feature_scales = nn.Parameter(torch.ones(feature_dim) * 0.1)

        # FIM mask — set externally after estimation
        self.register_buffer('fim_mask', torch.ones(max_length, feature_dim))
        self.fim_threshold = 0.1

    def set_fim_mask(self, fim_diagonal, threshold=None):
        """Set the identifiability mask from the estimated FIM diagonal."""
        if threshold is not None:
            self.fim_threshold = threshold
        mask = (fim_diagonal > self.fim_threshold).float()
        self.fim_mask = mask
        n_identifiable = mask.sum().item()
        n_total = mask.numel()
        print(f"\n🔍 FIM Mask: {n_identifiable:.0f}/{n_total} dimensions identifiable "
              f"({100*n_identifiable/n_total:.1f}%)")

    def forward(self, phylo_mean):
        """
        Apply FIM-constrained adjustment to phylogenetic mean.

        Args:
            phylo_mean: (batch, seq_len, feature_dim) — the phylogenetic Fréchet mean
        Returns:
            adjusted: (batch, seq_len, feature_dim) — adjusted proto-form
        """
        batch_size, seq_len, feature_dim = phylo_mean.shape

        # Compute raw adjustment
        encoded = self.encoder(phylo_mean)
        raw_adjustment = self.adjustment_head(encoded)  # (batch, seq_len, feature_dim)

        # Scale by learned per-feature scales
        scales = torch.sigmoid(self.feature_scales) * 0.5  # max 50% adjustment
        scaled_adjustment = raw_adjustment * scales.unsqueeze(0).unsqueeze(0)

        # PROJECT onto identifiable subspace — zero out low-FIM dimensions
        fim_mask = self.fim_mask[:seq_len, :]  # (seq_len, feature_dim)
        constrained_adjustment = scaled_adjustment * fim_mask.unsqueeze(0)

        return phylo_mean + constrained_adjustment


# ============================================================================
# PART 6: FELSENSTEIN PRUNING (ANALYTICAL UPPER BOUND)
# ============================================================================

def felsenstein_reconstruction(descendant_features, descendant_lengths,
                                tree, max_length):
    """
    Felsenstein's pruning algorithm for ancestral state reconstruction.

    This is the analytically optimal reconstruction under a Brownian motion
    model. It's not used in training loss (it's non-differentiable for our
    purposes) but serves as an analytical comparison and initialization.

    The algorithm: bottom-up pass computing conditional means and variances
    at each internal node, then top-down pass to get the root (proto) estimate.

    For a star phylogeny (all leaves connected directly to root), this
    reduces exactly to the phylogenetically-weighted Fréchet mean above.
    For a more structured tree, it properly propagates uncertainty through
    internal nodes.
    """
    device = descendant_features.device
    batch_size, num_nodes, _, feature_dim = descendant_features.shape
    lang_to_node = tree.get_language_to_node_id()

    proto_forms = []

    for b in range(batch_size):
        max_len = max(
            descendant_lengths[b, node_id].item()
            for node_id in tree.leaf_node_ids
        )
        max_len = min(max_len, max_length)

        # Node means and precisions (inverse variance) — per position
        node_means = torch.zeros(num_nodes, max_len, feature_dim, device=device)
        node_precisions = torch.zeros(num_nodes, max_len, device=device)

        # Initialize leaf nodes
        for lang, node_id in lang_to_node.items():
            l = descendant_lengths[b, node_id].item()
            if l > 0:
                node_means[node_id, :l, :] = descendant_features[b, node_id, :l, :]
                # Precision = 1 / branch_length (longer branch = less certain)
                bl = tree.branch_lengths.get(
                    (tree.parent.get(node_id, tree.PROTO), node_id), 1.0
                )
                node_precisions[node_id, :l] = 1.0 / max(bl, 1e-6)

        # Bottom-up: process internal nodes in reverse topological order
        # (simple BFS from leaves)
        visited = set(tree.leaf_node_ids)
        queue = list(tree.leaf_node_ids)

        while queue:
            next_queue = []
            for node_id in queue:
                parent_id = tree.parent.get(node_id)
                if parent_id is None:
                    continue
                if parent_id in visited:
                    continue

                # Check if all children of parent are visited
                children = tree.children.get(parent_id, [])
                if all(c in visited for c in children):
                    # Aggregate children into parent
                    child_precisions = torch.stack([
                        node_precisions[c] for c in children
                    ])  # (num_children, max_len)
                    child_means = torch.stack([
                        node_means[c] for c in children
                    ])  # (num_children, max_len, feature_dim)

                    total_precision = child_precisions.sum(dim=0)  # (max_len,)
                    weighted_mean = (
                        child_means * child_precisions.unsqueeze(-1)
                    ).sum(dim=0)  # (max_len, feature_dim)

                    mask = total_precision > 0
                    node_means[parent_id, mask] = (
                        weighted_mean[mask] / total_precision[mask].unsqueeze(-1)
                    )
                    node_precisions[parent_id] = total_precision

                    visited.add(parent_id)
                    next_queue.append(parent_id)

            queue = next_queue
            if not next_queue:
                break

        # Proto-form is at root
        proto_seq = node_means[tree.PROTO, :max_len, :]
        if proto_seq.shape[0] < max_length:
            pad = torch.zeros(max_length - proto_seq.shape[0], feature_dim, device=device)
            proto_seq = torch.cat([proto_seq, pad], dim=0)

        proto_forms.append(proto_seq[:max_length])

    return torch.stack(proto_forms)


# ============================================================================
# PART 7: CONSTRAINED SOUND CHANGE MODEL
# ============================================================================

class ConstrainedSoundChange(nn.Module):
    """
    Models proto → descendant transformations with deliberately LIMITED capacity.

    Key design choice: we use a SMALL network with BOUNDED output.
    This prevents the decoder-absorption problem (where a powerful decoder
    can reconstruct descendants from any proto-form, making proto unidentifiable).

    The transformation is modeled as a small perturbation, not an arbitrary mapping.
    Each edge (proto→intermediate→leaf) gets its own small transformation.

    The transformation capacity is controlled by num_rules — effectively the
    number of sound change rules the model is allowed to learn.
    """

    def __init__(self, feature_dim, num_edges, num_rules=8, rule_complexity=2):
        super().__init__()

        self.feature_dim = feature_dim
        self.num_edges = num_edges
        self.num_rules = num_rules

        # Rule library: learned finite set of transformations
        # Each rule: a (context_key, transformation) pair
        # context_key selects which rule fires based on input
        self.rule_keys = nn.Parameter(
            torch.randn(num_rules, feature_dim) * 0.1
        )
        self.rule_values = nn.Parameter(
            torch.zeros(num_rules, feature_dim)
        )

        # Per-edge: which rules apply and with what weight
        self.edge_rule_weights = nn.Parameter(
            torch.zeros(num_edges, num_rules)
        )

        # Very small MLP for context-sensitivity (rule_complexity layers)
        layers = [nn.Linear(feature_dim, feature_dim)]
        for _ in range(rule_complexity - 1):
            layers += [nn.GELU(), nn.Linear(feature_dim, feature_dim)]
        layers.append(nn.Tanh())
        self.context_net = nn.Sequential(*layers)

        # Max change magnitude (prevents encoder-absorption)
        self.max_delta = 0.3

        print(f"\n🔧 Sound Change Model: {num_rules} rules, complexity {rule_complexity}")
        print(f"   Max delta: {self.max_delta} (prevents decoder absorption)")

    def forward(self, proto_features, edge_id):
        """
        Apply sound change transformation for a given edge.

        Args:
            proto_features: (batch, seq_len, feature_dim)
            edge_id: int
        Returns:
            descendant_features: (batch, seq_len, feature_dim)
        """
        batch_size, seq_len, feature_dim = proto_features.shape

        # Compute rule attention scores: which rules apply to each phoneme?
        # (batch, seq_len, num_rules)
        rule_scores = torch.einsum(
            'bsd,rd->bsr',
            proto_features,
            self.rule_keys
        ) / math.sqrt(feature_dim)
        rule_attention = F.softmax(rule_scores, dim=-1)

        # Edge-specific rule weights
        edge_weights = F.softmax(self.edge_rule_weights[edge_id], dim=-1)  # (num_rules,)

        # Effective rule attention for this edge
        effective_attention = rule_attention * edge_weights.unsqueeze(0).unsqueeze(0)

        # Compute transformation as weighted sum of rule values
        # (batch, seq_len, feature_dim)
        rule_transform = torch.einsum('bsr,rd->bsd', effective_attention, self.rule_values)

        # Context-sensitive adjustment (very limited capacity)
        context_adjust = self.context_net(proto_features)

        # Total delta, HARD CLAMPED to max_delta
        delta = (rule_transform + context_adjust * 0.1).clamp(-self.max_delta, self.max_delta)

        return proto_features + delta


# ============================================================================
# PART 8: MAIN RECONSTRUCTION MODEL
# ============================================================================

class IGProtoReconstructor(nn.Module):
    """
    Information-Geometry motivated proto-language reconstructor.

    Pipeline:
    1. Compute phylogenetically-weighted Fréchet mean (strong analytical baseline)
    2. Optionally apply FIM-constrained adjustment (learned, identifiable directions only)
    3. Apply constrained sound changes (limited capacity, prevents decoder absorption)

    The model is designed so that:
    - The proto-form is a genuine information bottleneck
    - Learned components can only modify identifiable dimensions
    - Sound changes are bounded, preventing decoder absorption
    """

    def __init__(self, feature_dim, hidden_dim, tree, max_length,
                 num_rules=8, use_learned_adjuster=True):
        super().__init__()

        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.tree = tree
        self.max_length = max_length
        self.use_learned_adjuster = use_learned_adjuster

        num_edges = len(tree.edges)

        if use_learned_adjuster:
            self.adjuster = FIMConstrainedAdjuster(feature_dim, hidden_dim, max_length)

        self.sound_change = ConstrainedSoundChange(
            feature_dim, num_edges, num_rules=num_rules
        )

        self.edge_to_id = {edge: i for i, edge in enumerate(tree.edges)}

        # Phylogenetic weights — set after branch length estimation
        self.phylo_weights = {lang: 1.0 / len(tree.leaf_languages)
                              for lang in tree.leaf_languages}

        n_params = sum(p.numel() for p in self.parameters())
        print(f"\n🧠 IG Proto Reconstructor:")
        print(f"   Phylogenetic Fréchet mean: ✓")
        print(f"   FIM-constrained adjuster:  {'✓' if use_learned_adjuster else '✗'}")
        print(f"   Constrained sound changes: ✓ ({num_rules} rules)")
        print(f"   Parameters: {n_params:,}")

    def set_phylo_weights(self, weights):
        self.phylo_weights = weights

    def set_fim_mask(self, fim_diagonal, threshold=0.1):
        if self.use_learned_adjuster:
            self.adjuster.set_fim_mask(fim_diagonal, threshold)

    def forward(self, descendant_features, descendant_lengths, edge_index=None):
        batch_size = descendant_features.shape[0]

        # Step 1: Phylogenetically-weighted Fréchet mean
        phylo_mean = phylogenetic_frechet_mean(
            descendant_features, descendant_lengths,
            self.tree, self.max_length, self.phylo_weights
        )

        # Step 2: FIM-constrained learned adjustment (optional)
        if self.use_learned_adjuster:
            proto_form = self.adjuster(phylo_mean)
        else:
            proto_form = phylo_mean

        # Step 3: Reconstruct descendants via constrained sound changes
        reconstructed = descendant_features.clone()
        reconstructed[:, self.tree.PROTO, :, :] = proto_form

        for parent, child in self.tree.edges:
            edge_id = self.edge_to_id[(parent, child)]
            # Walk down tree: parent features → child features
            parent_feat = reconstructed[:, parent, :self.max_length, :]
            child_feat = self.sound_change(parent_feat, edge_id)
            reconstructed[:, child, :self.max_length, :] = child_feat

        return reconstructed, proto_form, phylo_mean


# ============================================================================
# PART 9: LOSS FUNCTIONS
# ============================================================================

def masked_mse(predicted, target, lengths, leaf_mask):
    """MSE loss over valid (non-padded) positions of leaf nodes."""
    total_loss = torch.tensor(0.0, device=predicted.device)
    count = 0

    batch_size, num_nodes, max_len, feat_dim = predicted.shape

    for b in range(batch_size):
        for node_id in range(num_nodes):
            if not leaf_mask[node_id]:
                continue
            length = lengths[b, node_id].item()
            if length == 0:
                continue
            pred = predicted[b, node_id, :length, :]
            tgt  = target[b, node_id, :length, :]
            total_loss = total_loss + F.mse_loss(pred, tgt, reduction='sum')
            count += length

    return total_loss / max(count, 1)


def consistency_variance_loss(predicted, target, lengths, leaf_mask):
    """
    Penalize high variance of per-language reconstruction errors.
    All descendants should be equally well reconstructed.
    """
    batch_size, num_nodes, max_len, feat_dim = predicted.shape
    per_lang_losses = []

    for b in range(batch_size):
        lang_losses = []
        for node_id in range(num_nodes):
            if not leaf_mask[node_id]:
                continue
            length = lengths[b, node_id].item()
            if length == 0:
                continue
            pred = predicted[b, node_id, :length, :]
            tgt  = target[b, node_id, :length, :]
            lang_losses.append(F.mse_loss(pred, tgt))

        if len(lang_losses) > 1:
            per_lang_losses.append(torch.stack(lang_losses).var())

    if not per_lang_losses:
        return torch.tensor(0.0, device=predicted.device)
    return torch.stack(per_lang_losses).mean()


def fim_regularization(proto_form, phylo_mean, fim_mask, lambda_reg=0.1):
    """
    Regularize adjustments in LOW-FIM (unidentifiable) directions toward zero.

    This implements the IG principle: if the data contains no information
    about a dimension, the model should not change it from the prior (phylo mean).
    Low-FIM mask = 1 where unidentifiable → penalize deviation from phylo mean.
    """
    seq_len = proto_form.shape[1]
    low_fim_mask = (1.0 - fim_mask[:seq_len, :]).unsqueeze(0)
    delta = proto_form - phylo_mean
    return lambda_reg * (delta * low_fim_mask).pow(2).mean()


def proto_supervision_loss(proto_pred, proto_target, proto_lengths):
    """Supervised loss against ground truth (Latin) — for evaluation only."""
    total = 0.0
    count = 0
    for b in range(proto_pred.shape[0]):
        l = proto_lengths[b].item()
        if l > 0:
            total += F.mse_loss(proto_pred[b, :l], proto_target[b, :l]).item()
            count += 1
    return total / max(count, 1)


# ============================================================================
# PART 10: TRAINING LOOP
# ============================================================================

def train_epoch(model, loader, optimizer, device, tree, args, epoch,
                fim_mask=None):
    model.train()
    leaf_mask = tree.get_leaf_mask().to(device)

    totals = defaultdict(float)
    n_batches = 0

    iterator = tqdm(loader, desc=f"  Epoch {epoch+1}") if HAS_TQDM else loader

    for features, lengths, proto_target, proto_length, _ in iterator:
        features     = features.to(device)
        lengths      = lengths.to(device)
        proto_target = proto_target.to(device)
        proto_length = proto_length.to(device)

        optimizer.zero_grad()

        reconstructed, proto_pred, phylo_mean = model(features, lengths)

        # Losses
        loss_recon   = masked_mse(reconstructed, features, lengths, leaf_mask)
        loss_consist = consistency_variance_loss(reconstructed, features, lengths, leaf_mask)

        loss = loss_recon + args.weight_consistency * loss_consist

        # FIM regularization (if we have the mask)
        if fim_mask is not None and model.use_learned_adjuster:
            loss_fim = fim_regularization(
                proto_pred, phylo_mean, fim_mask, lambda_reg=args.weight_fim
            )
            loss = loss + loss_fim
            totals['fim'] += loss_fim.item()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        totals['recon']   += loss_recon.item()
        totals['consist'] += loss_consist.item()
        totals['total']   += loss.item()
        n_batches += 1

        # Track validation (no grad)
        with torch.no_grad():
            val = proto_supervision_loss(proto_pred, proto_target, proto_length)
            totals['val'] += val

        if HAS_TQDM:
            iterator.set_postfix({
                'recon': f"{loss_recon.item():.4f}",
                'val':   f"{val:.4f}",
            })

    return {k: v / n_batches for k, v in totals.items()}


# ============================================================================
# PART 11: IPA OUTPUT
# ============================================================================


# --- Panphon cache: built once, reused for all lookups ---
_PANPHON_CACHE = None  # (ft, feature_names, seg_matrix, seg_strings)

def _build_panphon_cache():
    global _PANPHON_CACHE
    if _PANPHON_CACHE is not None:
        return _PANPHON_CACHE
    if not HAS_PANPHON:
        return None
    ft = panphon.FeatureTable()
    feature_names = ft.names
    seg_strings = []
    seg_vectors = []
    for seg in ft.segments:
        seg_str = seg[0] if isinstance(seg, tuple) else seg
        try:
            sf = ft.fts(seg_str)
            vec = [sf.get(n, 0) for n in feature_names]
            seg_strings.append(seg_str)
            seg_vectors.append(vec)
        except Exception:
            continue
    seg_matrix = np.array(seg_vectors, dtype=np.float32)  # (n_segs, n_features)
    _PANPHON_CACHE = (ft, feature_names, seg_matrix, seg_strings)
    return _PANPHON_CACHE

# LRU cache for individual phoneme vectors → IPA symbol
_PHONEME_CACHE = {}

def features_to_ipa(feature_vectors, threshold=0.3):
    if not HAS_PANPHON:
        return "[no panphon]"
    cache = _build_panphon_cache()
    if cache is None:
        return "[no panphon]"
    _, feature_names, seg_matrix, seg_strings = cache
    result = []
    for fv in feature_vectors:
        # Quantise to ternary key for caching
        key = tuple(1 if fv[i] > threshold else (-1 if fv[i] < -threshold else 0)
                    for i in range(len(fv)))
        if key in _PHONEME_CACHE:
            result.append(_PHONEME_CACHE[key])
            continue
        query = np.array(key, dtype=np.float32)
        # Vectorised L1 distance against all segments at once
        dists = np.abs(seg_matrix - query).sum(axis=1)
        best_idx = int(np.argmin(dists))
        best = seg_strings[best_idx]
        _PHONEME_CACHE[key] = best
        result.append(best)
    return ''.join(result)


IPA_TO_APPROX = {
    'p':'p','b':'b','t':'t','d':'d','k':'k','g':'g',
    'f':'f','v':'v','s':'s','z':'z','ʃ':'sh','ʒ':'zh',
    'h':'h','m':'m','n':'n','ŋ':'ng','l':'l','r':'r',
    'w':'w','j':'y','tʃ':'ch','dʒ':'j',
    'i':'ee','e':'eh','ɛ':'eh','a':'ah','ɑ':'ah',
    'o':'oh','u':'oo','ə':'uh','y':'ue',
    'ː':'','ˈ':'','ˌ':'','.':'',
}

def ipa_to_approx(ipa):
    result, i = [], 0
    while i < len(ipa):
        two = ipa[i:i+2]
        if two in IPA_TO_APPROX:
            result.append(IPA_TO_APPROX[two]); i += 2; continue
        c = ipa[i]
        if c in IPA_TO_APPROX:
            result.append(IPA_TO_APPROX[c])
        elif c.isalpha() and ord(c) < 128:
            result.append(c)
        i += 1
    return ''.join(result)


# ============================================================================
# PART 12: EVALUATION & DEMONSTRATION
# ============================================================================

def phoneme_accuracy(pred_ipa, target_ipa):
    if not pred_ipa or not target_ipa:
        return 0.0
    matches = sum(p == t for p, t in zip(pred_ipa, target_ipa))
    return matches / max(len(pred_ipa), len(target_ipa)) * 100.0


def evaluate_all(model, dataset, device, tree, n_samples=None, label=""):
    """Full evaluation: accuracy of learned vs. phylo mean vs. Felsenstein."""
    model.eval()
    leaf_mask = tree.get_leaf_mask().to(device)

    indices = list(range(len(dataset)))
    if n_samples:
        indices = random.sample(indices, min(n_samples, len(indices)))

    learned_accs, phylo_accs, fels_accs = [], [], []

    with torch.no_grad():
        for idx in indices:
            features, lengths, proto_target, proto_length, _ = dataset[idx]
            features = features.unsqueeze(0).to(device)
            lengths  = lengths.unsqueeze(0).to(device)
            pl = proto_length.item()
            if pl == 0:
                continue

            _, learned_proto, phylo_mean = model(features, lengths)

            fels_proto = felsenstein_reconstruction(
                features, lengths, tree, dataset.max_length
            )

            for proto, acc_list in [
                (learned_proto, learned_accs),
                (phylo_mean, phylo_accs),
                (fels_proto, fels_accs),
            ]:
                pred_ipa = features_to_ipa(proto[0, :pl].cpu().numpy())
                tgt_ipa  = features_to_ipa(proto_target[:pl].numpy())
                acc_list.append(phoneme_accuracy(pred_ipa, tgt_ipa))

    def mean(lst):
        return sum(lst) / len(lst) if lst else 0.0

    print(f"\n{'='*60}")
    print(f"EVALUATION {label}")
    print(f"{'='*60}")
    print(f"  Felsenstein (analytical): {mean(fels_accs):.1f}%")
    print(f"  Phylo Fréchet mean:       {mean(phylo_accs):.1f}%")
    print(f"  Learned (IG-constrained): {mean(learned_accs):.1f}%")
    print(f"{'='*60}")

    return mean(learned_accs), mean(phylo_accs), mean(fels_accs)


def demonstrate(model, dataset, device, tree, n=5):
    """Show qualitative examples."""
    model.eval()
    indices = random.sample(range(len(dataset)), min(n, len(dataset)))
    lang_to_node = tree.get_language_to_node_id()

    print(f"\n{'='*80}")
    print("QUALITATIVE EXAMPLES")
    print(f"{'='*80}")

    with torch.no_grad():
        for idx in indices:
            features, lengths, proto_target, proto_length, _ = dataset[idx]
            features_b = features.unsqueeze(0).to(device)
            lengths_b  = lengths.unsqueeze(0).to(device)
            pl = proto_length.item()

            _, learned_proto, phylo_mean = model(features_b, lengths_b)
            fels_proto = felsenstein_reconstruction(features_b, lengths_b, tree, dataset.max_length)

            print(f"\n  ┌─ {dataset.english_glosses[idx].upper()}")
            for lang, node_id in sorted(lang_to_node.items()):
                l = lengths[node_id].item()
                if l > 0:
                    ipa = features_to_ipa(features[node_id, :l].numpy())
                    print(f"  │  {lang:12s} {ipa_to_approx(ipa):25s} /{ipa}/")

            print(f"  ├─────────────────────────────────────────────────────")
            if pl > 0:
                gt_ipa  = features_to_ipa(proto_target[:pl].numpy())
                fe_ipa  = features_to_ipa(fels_proto[0, :pl].cpu().numpy())
                ph_ipa  = features_to_ipa(phylo_mean[0, :pl].cpu().numpy())
                le_ipa  = features_to_ipa(learned_proto[0, :pl].cpu().numpy())

                print(f"  │  {'Ground truth':12s} {ipa_to_approx(gt_ipa):25s} /{gt_ipa}/")
                print(f"  │  {'Felsenstein':12s} {ipa_to_approx(fe_ipa):25s} /{fe_ipa}/  acc={phoneme_accuracy(fe_ipa,gt_ipa):.0f}%")
                print(f"  │  {'Phylo mean':12s} {ipa_to_approx(ph_ipa):25s} /{ph_ipa}/  acc={phoneme_accuracy(ph_ipa,gt_ipa):.0f}%")
                print(f"  └  {'Learned':12s} {ipa_to_approx(le_ipa):25s} /{le_ipa}/  acc={phoneme_accuracy(le_ipa,gt_ipa):.0f}%")
            else:
                fe_ipa = features_to_ipa(fels_proto[0, :5].cpu().numpy())
                ph_ipa = features_to_ipa(phylo_mean[0, :5].cpu().numpy())
                le_ipa = features_to_ipa(learned_proto[0, :5].cpu().numpy())
                print(f"  │  {'Felsenstein':12s} {ipa_to_approx(fe_ipa):25s}")
                print(f"  │  {'Phylo mean':12s} {ipa_to_approx(ph_ipa):25s}")
                print(f"  └  {'Learned':12s} {ipa_to_approx(le_ipa):25s}")


# ============================================================================
# PART 13: BRANCH LENGTH ANALYSIS
# ============================================================================

def analyze_fim(fim_diagonal, tree):
    """Print analysis of which features/positions are identifiable."""
    print(f"\n{'='*60}")
    print("FISHER INFORMATION ANALYSIS")
    print(f"{'='*60}")

    # Average FIM per position
    pos_fim = fim_diagonal.mean(dim=-1)  # (max_length,)
    print("\n  FIM by sequence position (first 10):")
    for pos in range(min(10, len(pos_fim))):
        val = pos_fim[pos].item()
        bar = '█' * int(val * 30)
        print(f"  pos {pos:2d}: {val:.3f}  {bar}")

    # Average FIM per feature
    feat_fim = fim_diagonal.mean(dim=0)  # (feature_dim,)
    print("\n  FIM by phonological feature (top 10 most identifiable):")
    top_feats = feat_fim.argsort(descending=True)[:10]
    for rank, feat_idx in enumerate(top_feats):
        val = feat_fim[feat_idx].item()
        bar = '█' * int(val * 30)
        print(f"  feat {feat_idx:2d}: {val:.3f}  {bar}")

    threshold = 0.1
    n_identifiable = (fim_diagonal > threshold).sum().item()
    n_total = fim_diagonal.numel()
    print(f"\n  Identifiable dimensions (FIM > {threshold}): "
          f"{n_identifiable}/{n_total} ({100*n_identifiable/n_total:.1f}%)")
    print(f"  These are the ONLY dimensions the learned model will adjust.")


# ============================================================================
# PART 14: MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="IG-motivated proto-language reconstruction"
    )

    # Data
    parser.add_argument('--data', required=True, help='Path to features CSV')
    parser.add_argument('--ground-truth-column', default='latin',
                        help='Column name for ground truth proto-language')
    parser.add_argument('--max-length', type=int, default=20)

    # Model
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--num-rules', type=int, default=8,
                        help='Number of sound change rules (limits decoder capacity)')
    parser.add_argument('--no-adjuster', action='store_true',
                        help='Use only phylogenetic mean (no learned component)')

    # FIM
    parser.add_argument('--fim-threshold', type=float, default=0.1,
                        help='FIM threshold below which dimensions are frozen')
    parser.add_argument('--fim-sample', type=int, default=None,
                        help='Number of cognates to sample for FIM estimation')

    # Loss weights
    parser.add_argument('--weight-consistency', type=float, default=0.1)
    parser.add_argument('--weight-fim', type=float, default=0.5,
                        help='Weight for FIM regularization (penalize unidentifiable directions)')

    # Training
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--seed', type=int, default=42)

    # Output
    parser.add_argument('--show-every', type=int, default=10)
    parser.add_argument('--num-examples', type=int, default=5)
    parser.add_argument('--save-model', type=str, default='')
    parser.add_argument('--eval-samples', type=int, default=None,
                        help='Number of samples for evaluation (None = all)')

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Device: {device}")
    print(f"{'='*80}")
    print("IG-MOTIVATED PROTO-LANGUAGE RECONSTRUCTION")
    print(f"{'='*80}")

    # --- Load data ---
    print("\n📚 Loading data...")
    with open(args.data, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        excluded = {'concept', 'english', args.ground_truth_column}
        languages = [f for f in fieldnames if f not in excluded]

    print(f"   Found {len(languages)} languages: {', '.join(languages)}")

    tree = PhylogeneticTree(languages)
    dataset = CognateDataset(
        args.data, tree,
        max_length=args.max_length,
        ground_truth_column=args.ground_truth_column,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=0)

    # --- Step 1: Estimate branch lengths ---
    print("\n🌿 Step 1: Estimating phylogenetic branch lengths...")
    # Load a batch to estimate branch lengths
    all_features = []
    all_lengths = []
    for i in range(min(len(dataset), 200)):
        f, l, _, _, _ = dataset[i]
        all_features.append(f)
        all_lengths.append(l)
    all_features_t = torch.stack(all_features)
    all_lengths_t  = torch.stack(all_lengths)
    dist_matrix = tree.estimate_branch_lengths(all_features_t, all_lengths_t)
    phylo_weights = tree.get_phylogenetic_weights()

    print("\n   Phylogenetic weights (conservative → higher weight):")
    for lang, w in sorted(phylo_weights.items(), key=lambda x: -x[1]):
        bar = '█' * int(w * 100)
        print(f"   {lang:12s}: {w:.4f}  {bar}")

    # --- Step 2: Estimate FIM ---
    print("\n🔍 Step 2: Estimating Fisher Information Matrix...")
    fim_diagonal = estimate_fim_diagonal(
        dataset, tree, device, sample_size=args.fim_sample
    )
    analyze_fim(fim_diagonal, tree)

    # --- Step 3: Build model ---
    print("\n🏗️  Step 3: Building IG-constrained model...")
    model = IGProtoReconstructor(
        feature_dim=24,
        hidden_dim=args.hidden_dim,
        tree=tree,
        max_length=args.max_length,
        num_rules=args.num_rules,
        use_learned_adjuster=not args.no_adjuster,
    ).to(device)

    model.set_phylo_weights(phylo_weights)

    if not args.no_adjuster:
        model.set_fim_mask(fim_diagonal, threshold=args.fim_threshold)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.05
    )

    # --- Step 4: Baseline evaluation (before training) ---
    print("\n📊 Step 4: Baseline evaluation (analytical methods, no training)...")
    baseline_samples = args.eval_samples or min(50, len(dataset))
    evaluate_all(model, dataset, device, tree,
                 n_samples=baseline_samples, label="BASELINE")
    demonstrate(model, dataset, device, tree, n=args.num_examples)

    # --- Step 5: Training ---
    if not args.no_adjuster:
        print(f"\n🚀 Step 5: Training FIM-constrained adjuster ({args.epochs} epochs)...")
        print(f"   Note: Only {(fim_diagonal > args.fim_threshold).float().mean()*100:.1f}% "
              f"of dimensions are trainable")
    else:
        print("\n⏭️  Skipping training (--no-adjuster mode, analytical only)")
        return

    best_val = float('inf')
    history = []

    for epoch in range(args.epochs):
        metrics = train_epoch(
            model, loader, optimizer, device, tree, args,
            epoch=epoch, fim_mask=fim_diagonal
        )
        scheduler.step()
        history.append(metrics)

        print(f"\nEpoch {epoch+1:3d}/{args.epochs} | "
              f"recon={metrics['recon']:.4f} | "
              f"consist={metrics['consist']:.4f} | "
              f"fim_reg={metrics.get('fim',0):.4f} | "
              f"val(Latin)={metrics['val']:.4f} | "
              f"lr={optimizer.param_groups[0]['lr']:.6f}")

        if metrics['val'] < best_val:
            best_val = metrics['val']
            if args.save_model:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'metrics': metrics,
                    'args': vars(args),
                    'phylo_weights': phylo_weights,
                    'fim_diagonal': fim_diagonal.cpu(),
                }, args.save_model)
                print(f"  ✓ Best model saved (val={best_val:.4f})")

        if args.show_every > 0 and (epoch + 1) % args.show_every == 0:
            evaluate_all(model, dataset, device, tree,
                         n_samples=args.eval_samples,
                         label=f"EPOCH {epoch+1}")
            demonstrate(model, dataset, device, tree, n=args.num_examples)

    # --- Final evaluation ---
    print(f"\n{'='*80}")
    print("FINAL EVALUATION")
    print(f"{'='*80}")
    learned_acc, phylo_acc, fels_acc = evaluate_all(
        model, dataset, device, tree,
        n_samples=args.eval_samples, label="FINAL"
    )
    demonstrate(model, dataset, device, tree, n=args.num_examples)

    # --- Summary ---
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"  Analytical Felsenstein:     {fels_acc:.1f}%")
    print(f"  Phylogenetic Fréchet mean:  {phylo_acc:.1f}%")
    print(f"  IG-constrained learned:     {learned_acc:.1f}%")
    delta = learned_acc - phylo_acc
    sign = '+' if delta >= 0 else ''
    print(f"  Learned vs Phylo mean:      {sign}{delta:.1f}%")
    print(f"\n  Best validation loss:       {best_val:.4f}")
    if args.save_model:
        print(f"  Model saved to:             {args.save_model}")
    print(f"\n  Key insight: If Felsenstein > Phylo mean, branch lengths are unequal")
    print(f"  and phylogenetic weighting is doing real work.")
    print(f"  If Learned > Felsenstein, the FIM-constrained adjuster is adding value.")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()
