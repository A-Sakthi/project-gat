"""
Dynamic Graph Construction Module for ST-GAT IDS

This module handles:
1. Temporal segmentation using sliding windows
2. Dynamic graph construction from network flows
3. Time decay mechanism for edge weights
4. Node and edge feature extraction
"""

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from collections import defaultdict
from datetime import datetime, timedelta
from tqdm import tqdm

from config import (
    WINDOW_SIZE, STEP_SIZE, DECAY_RATE, DEVICE, RANDOM_SEED
)


class DynamicGraphBuilder:
    """Builds temporal sequence of graphs from network flow data"""
    
    def __init__(self, window_size=WINDOW_SIZE, step_size=STEP_SIZE, decay_rate=DECAY_RATE):
        self.window_size = window_size
        self.step_size = step_size
        self.decay_rate = decay_rate
        self.ip_to_idx = {}
        self.edge_weights = {}  # Persistent edge weights for decay
        
    def parse_timestamp(self, ts):
        """Parse timestamp string to datetime"""
        if isinstance(ts, pd.Timestamp):
            return ts
        if pd.isna(ts):
            return None
        try:
            # Try multiple formats
            for fmt in ['%d/%m/%Y %I:%M:%S %p', '%Y-%m-%d %H:%M:%S', '%d/%m/%Y %H:%M:%S']:
                try:
                    return datetime.strptime(str(ts), fmt)
                except:
                    continue
            return pd.to_datetime(ts)
        except:
            return None
    
    def create_temporal_windows(self, df, feature_columns):
        """Create temporal windows from the dataframe"""
        print("\nCreating temporal windows...")
        
        # Check if timestamp column exists
        if 'Timestamp' not in df.columns:
            # Create synthetic timestamps for window creation
            print("  → No timestamp column, creating synthetic temporal ordering...")
            n_samples = len(df)
            samples_per_window = max(100, n_samples // 50)  # At least 50 windows
            
            windows = []
            for i in range(0, n_samples, samples_per_window):
                window_df = df.iloc[i:i+samples_per_window].copy()
                if len(window_df) > 0:
                    windows.append(window_df)
            
            print(f"  ✓ Created {len(windows)} windows (synthetic)")
            return windows
        
        # Parse timestamps
        df = df.copy()
        df['parsed_timestamp'] = df['Timestamp'].apply(self.parse_timestamp)
        df = df.dropna(subset=['parsed_timestamp'])
        df = df.sort_values('parsed_timestamp')
        
        if len(df) == 0:
            raise ValueError("No valid timestamps found!")
        
        # Get time range
        min_time = df['parsed_timestamp'].min()
        max_time = df['parsed_timestamp'].max()
        total_duration = (max_time - min_time).total_seconds()
        
        print(f"  Time range: {min_time} to {max_time}")
        print(f"  Total duration: {total_duration:.2f} seconds")
        
        # Create windows
        windows = []
        current_time = min_time
        
        while current_time < max_time:
            window_end = current_time + timedelta(seconds=self.window_size)
            
            # Get flows in this window
            mask = (df['parsed_timestamp'] >= current_time) & (df['parsed_timestamp'] < window_end)
            window_df = df[mask].copy()
            
            if len(window_df) > 0:
                windows.append(window_df)
            
            current_time += timedelta(seconds=self.step_size)
        
        print(f"  ✓ Created {len(windows)} temporal windows")
        return windows
    
    def get_ip_index(self, ip):
        """Get or create index for an IP address"""
        if ip not in self.ip_to_idx:
            self.ip_to_idx[ip] = len(self.ip_to_idx)
        return self.ip_to_idx[ip]
    
    def apply_time_decay(self, delta_t=1):
        """Apply exponential time decay to all edge weights"""
        decay_factor = np.exp(-self.decay_rate * delta_t)
        for edge in list(self.edge_weights.keys()):
            self.edge_weights[edge] *= decay_factor
            # Remove edges with very small weights
            if self.edge_weights[edge] < 0.01:
                del self.edge_weights[edge]
    
    def build_graph_from_window(self, window_df, feature_columns, window_idx):
        """Build a single graph from a time window"""
        
        if 'Src IP' not in window_df.columns or 'Dst IP' not in window_df.columns:
            # Create dummy edges based on row indices
            n_nodes = min(len(window_df), 100)
            edges = []
            for i in range(n_nodes - 1):
                edges.append((i, i + 1))
            
            # Node features from flow features
            node_features = window_df[feature_columns].values[:n_nodes]
            labels = window_df['Label'].values[:n_nodes]
            
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous() if edges else torch.zeros((2, 0), dtype=torch.long)
            
            return Data(
                x=torch.tensor(node_features, dtype=torch.float32),
                edge_index=edge_index,
                y=torch.tensor(labels, dtype=torch.long),
                num_nodes=n_nodes
            )
        
        # Extract unique IPs (nodes)
        src_ips = window_df['Src IP'].unique()
        dst_ips = window_df['Dst IP'].unique()
        all_ips = list(set(src_ips) | set(dst_ips))
        
        # Create local IP mapping for this window
        local_ip_map = {ip: idx for idx, ip in enumerate(all_ips)}
        num_nodes = len(all_ips)
        
        if num_nodes == 0:
            return None
        
        # Build edges and aggregate edge features
        edges = []
        edge_features_list = []
        edge_labels = []
        
        # Group by source-destination pairs
        grouped = window_df.groupby(['Src IP', 'Dst IP'])
        
        for (src_ip, dst_ip), group in grouped:
            src_idx = local_ip_map[src_ip]
            dst_idx = local_ip_map[dst_ip]
            
            edges.append((src_idx, dst_idx))
            
            # Aggregate edge features (mean of all flows between these IPs)
            edge_feat = group[feature_columns].mean().values
            edge_features_list.append(edge_feat)
            
            # Edge label (1 if any flow is attack)
            edge_label = 1 if group['Label'].sum() > 0 else 0
            edge_labels.append(edge_label)
            
            # Update persistent edge weights
            edge_key = (src_ip, dst_ip)
            if edge_key not in self.edge_weights:
                self.edge_weights[edge_key] = 0
            self.edge_weights[edge_key] += len(group)  # Weight by number of flows
        
        if not edges:
            return None
        
        # Build node features by aggregating edge features
        node_features = np.zeros((num_nodes, len(feature_columns)))
        node_degrees = np.zeros(num_nodes)
        node_labels = np.zeros(num_nodes)
        
        for idx, (src_idx, dst_idx) in enumerate(edges):
            # Add edge features to node features
            node_features[src_idx] += edge_features_list[idx]
            node_features[dst_idx] += edge_features_list[idx]
            node_degrees[src_idx] += 1
            node_degrees[dst_idx] += 1
            
            # Node is attack if any connected edge is attack
            if edge_labels[idx] == 1:
                node_labels[src_idx] = 1
                node_labels[dst_idx] = 1
        
        # Average node features
        node_degrees = np.maximum(node_degrees, 1)  # Avoid division by zero
        node_features = node_features / node_degrees[:, np.newaxis]
        
        # Add degree as a feature (normalized)
        max_degree = node_degrees.max() if node_degrees.max() > 0 else 1
        normalized_degrees = node_degrees / max_degree
        node_features = np.column_stack([node_features, normalized_degrees])
        
        # Create edge_index tensor
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        
        # Apply time decay weights to edges
        edge_weights = []
        for (src_ip, dst_ip) in zip(window_df.groupby(['Src IP', 'Dst IP']).groups.keys()):
            edge_key = (src_ip[0] if isinstance(src_ip, tuple) else src_ip, 
                       dst_ip if not isinstance(src_ip, tuple) else src_ip[1])
            weight = self.edge_weights.get(edge_key, 1.0)
            edge_weights.append(weight)
        
        # Normalize edge weights
        max_weight = max(edge_weights) if edge_weights else 1
        edge_weights = [w / max_weight for w in edge_weights]
        
        # Create PyG Data object
        data = Data(
            x=torch.tensor(node_features, dtype=torch.float32),
            edge_index=edge_index,
            edge_attr=torch.tensor(edge_weights, dtype=torch.float32).unsqueeze(1),
            y=torch.tensor(node_labels, dtype=torch.long),
            num_nodes=num_nodes
        )
        
        return data
    
    def build_graph_sequence(self, df, feature_columns):
        """Build a sequence of graphs from the dataframe"""
        print("\n" + "=" * 60)
        print("BUILDING DYNAMIC GRAPH SEQUENCE")
        print("=" * 60)
        
        # Reset state
        self.ip_to_idx = {}
        self.edge_weights = {}
        
        # Create temporal windows
        windows = self.create_temporal_windows(df, feature_columns)
        
        # Build graphs for each window
        graphs = []
        print("\nConstructing graphs...")
        
        for idx, window_df in enumerate(tqdm(windows, desc="Building graphs")):
            # Apply time decay before building new graph
            if idx > 0:
                self.apply_time_decay(delta_t=self.step_size)
            
            # Build graph
            graph = self.build_graph_from_window(window_df, feature_columns, idx)
            
            if graph is not None:
                graphs.append(graph)
        
        print(f"\n✓ Built {len(graphs)} graph snapshots")
        
        # Print statistics
        if graphs:
            avg_nodes = np.mean([g.num_nodes for g in graphs])
            avg_edges = np.mean([g.edge_index.shape[1] for g in graphs])
            print(f"  Average nodes per graph: {avg_nodes:.2f}")
            print(f"  Average edges per graph: {avg_edges:.2f}")
        
        return graphs


class FlowBasedGraphBuilder:
    """
    Alternative: Build graphs where each flow is a node
    Better for datasets without clear IP structure
    """
    
    def __init__(self, nodes_per_graph=500, overlap=100):
        self.nodes_per_graph = nodes_per_graph
        self.overlap = overlap
        self.decay_rate = DECAY_RATE
    
    def build_knn_edges(self, features, k=5):
        """Build edges based on k-nearest neighbors in feature space"""
        from sklearn.neighbors import NearestNeighbors
        
        n_samples = len(features)
        k = min(k, n_samples - 1)
        
        if k <= 0:
            return torch.zeros((2, 0), dtype=torch.long)
        
        nbrs = NearestNeighbors(n_neighbors=k + 1, algorithm='ball_tree').fit(features)
        distances, indices = nbrs.kneighbors(features)
        
        # Create edges
        edges = []
        for i in range(n_samples):
            for j in indices[i][1:]:  # Skip self
                edges.append((i, j))
        
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        return edge_index
    
    def build_graph_sequence(self, df, feature_columns):
        """Build sequence of graphs using flow-based approach"""
        print("\n" + "=" * 60)
        print("BUILDING FLOW-BASED GRAPH SEQUENCE")
        print("=" * 60)
        
        features = df[feature_columns].values
        labels = df['Label'].values
        n_samples = len(df)
        
        print(f"Total samples: {n_samples}")
        print(f"Nodes per graph: {self.nodes_per_graph}")
        
        graphs = []
        step = self.nodes_per_graph - self.overlap
        
        for start_idx in tqdm(range(0, n_samples - self.nodes_per_graph + 1, step), desc="Building graphs"):
            end_idx = start_idx + self.nodes_per_graph
            
            # Extract window features and labels
            window_features = features[start_idx:end_idx]
            window_labels = labels[start_idx:end_idx]
            
            # Build edges using KNN
            edge_index = self.build_knn_edges(window_features, k=5)
            
            # Apply time decay weight (based on position in sequence)
            t = len(graphs)
            decay_weights = np.exp(-self.decay_rate * np.arange(self.nodes_per_graph)[::-1] / self.nodes_per_graph)
            
            # Weight features by recency
            weighted_features = window_features * decay_weights[:, np.newaxis]
            
            # Create graph
            data = Data(
                x=torch.tensor(weighted_features, dtype=torch.float32),
                edge_index=edge_index,
                y=torch.tensor(window_labels, dtype=torch.long),
                num_nodes=self.nodes_per_graph
            )
            graphs.append(data)
        
        print(f"\n✓ Built {len(graphs)} graph snapshots")
        return graphs


def create_graph_batches(graphs, batch_size=32, shuffle=True):
    """Create batches of graph sequences for training"""
    from torch_geometric.loader import DataLoader
    
    if shuffle:
        np.random.seed(RANDOM_SEED)
        indices = np.random.permutation(len(graphs))
        graphs = [graphs[i] for i in indices]
    
    loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
    return loader


if __name__ == "__main__":
    # Test graph construction
    from preprocessing import DataPreprocessor
    
    preprocessor = DataPreprocessor()
    train_df, feature_cols = preprocessor.load_training_data()
    
    # Test flow-based graph builder
    builder = FlowBasedGraphBuilder(nodes_per_graph=500)
    graphs = builder.build_graph_sequence(train_df, feature_cols)
    
    print(f"\nFirst graph: {graphs[0]}")
