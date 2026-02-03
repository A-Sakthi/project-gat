"""
Spatio-Temporal Graph Attention Network (ST-GAT) Model

This module implements:
1. Graph Attention Layer (Spatial modeling)
2. GRU Layer (Temporal modeling)
3. Time Decay mechanism
4. Complete ST-GAT architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch

from config import (
    GAT_HIDDEN_DIM, GAT_HEADS, GAT_DROPOUT, GAT_LAYERS,
    GRU_HIDDEN_DIM, GRU_LAYERS, GRU_DROPOUT, FC_HIDDEN_DIM, DEVICE
)


class GraphAttentionEncoder(nn.Module):
    """
    Graph Attention Network for spatial feature extraction
    Captures dependencies between nodes (IP addresses/flows)
    """
    
    def __init__(self, input_dim, hidden_dim=GAT_HIDDEN_DIM, heads=GAT_HEADS, 
                 dropout=GAT_DROPOUT, num_layers=GAT_LAYERS):
        super(GraphAttentionEncoder, self).__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # GAT layers
        self.gat_layers = nn.ModuleList()
        
        # First GAT layer
        self.gat_layers.append(
            GATConv(hidden_dim, hidden_dim, heads=heads, dropout=dropout, concat=True)
        )
        
        # Subsequent GAT layers
        for _ in range(num_layers - 1):
            self.gat_layers.append(
                GATConv(hidden_dim * heads, hidden_dim, heads=heads, dropout=dropout, concat=True)
            )
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim * heads, hidden_dim)
        
        # Layer normalization
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim * heads) for _ in range(num_layers)
        ])
        
    def forward(self, x, edge_index, edge_attr=None):
        """
        Args:
            x: Node features [num_nodes, input_dim]
            edge_index: Edge connectivity [2, num_edges]
            edge_attr: Optional edge weights [num_edges, 1]
        
        Returns:
            Node embeddings [num_nodes, hidden_dim]
        """
        # Input projection
        x = self.input_proj(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Apply GAT layers
        for i, gat_layer in enumerate(self.gat_layers):
            x_residual = x
            x = gat_layer(x, edge_index)
            x = self.layer_norms[i](x)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            
            # Residual connection (project if dimensions differ)
            if x_residual.shape[-1] != x.shape[-1]:
                x_residual = F.pad(x_residual, (0, x.shape[-1] - x_residual.shape[-1]))
            x = x + x_residual
        
        # Output projection
        x = self.output_proj(x)
        
        return x


class TemporalGRU(nn.Module):
    """
    GRU layer for temporal modeling
    Captures evolution of attack patterns over time
    """
    
    def __init__(self, input_dim, hidden_dim=GRU_HIDDEN_DIM, 
                 num_layers=GRU_LAYERS, dropout=GRU_DROPOUT):
        super(TemporalGRU, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
    def forward(self, x, hidden=None):
        """
        Args:
            x: Temporal sequence [batch, seq_len, input_dim]
            hidden: Previous hidden state
        
        Returns:
            output: GRU output [batch, seq_len, hidden_dim]
            hidden: Updated hidden state
        """
        output, hidden = self.gru(x, hidden)
        output = self.layer_norm(output)
        return output, hidden
    
    def init_hidden(self, batch_size, device):
        """Initialize hidden state"""
        return torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)


class TimeDecayModule(nn.Module):
    """
    Learnable time decay mechanism
    w_{ij}^{(t)} = w_{ij}^{(t-1)} * e^{-λΔt}
    """
    
    def __init__(self, initial_decay_rate=0.2):
        super(TimeDecayModule, self).__init__()
        # Learnable decay rate
        self.decay_rate = nn.Parameter(torch.tensor(initial_decay_rate))
        
    def forward(self, edge_weights, delta_t=1.0):
        """
        Apply time decay to edge weights
        
        Args:
            edge_weights: Current edge weights [num_edges]
            delta_t: Time difference
        
        Returns:
            Decayed edge weights
        """
        decay_factor = torch.exp(-self.decay_rate * delta_t)
        return edge_weights * decay_factor


class SpatioTemporalGAT(nn.Module):
    """
    Complete Spatio-Temporal Graph Attention Network
    
    Architecture:
    1. Graph Attention Encoder (Spatial)
    2. Temporal GRU (Temporal)
    3. Time Decay Mechanism
    4. Classification Head
    """
    
    def __init__(self, input_dim, num_classes=2, 
                 gat_hidden=GAT_HIDDEN_DIM, gat_heads=GAT_HEADS, gat_layers=GAT_LAYERS,
                 gru_hidden=GRU_HIDDEN_DIM, gru_layers=GRU_LAYERS,
                 fc_hidden=FC_HIDDEN_DIM, dropout=0.3):
        super(SpatioTemporalGAT, self).__init__()
        
        self.input_dim = input_dim
        self.gat_hidden = gat_hidden
        self.gru_hidden = gru_hidden
        
        # Spatial encoder (GAT)
        self.spatial_encoder = GraphAttentionEncoder(
            input_dim=input_dim,
            hidden_dim=gat_hidden,
            heads=gat_heads,
            dropout=dropout,
            num_layers=gat_layers
        )
        
        # Temporal encoder (GRU)
        self.temporal_encoder = TemporalGRU(
            input_dim=gat_hidden,
            hidden_dim=gru_hidden,
            num_layers=gru_layers,
            dropout=dropout
        )
        
        # Time decay module
        self.time_decay = TimeDecayModule(initial_decay_rate=0.2)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(gru_hidden, fc_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, fc_hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden // 2, num_classes)
        )
        
        # Node-level classifier (for individual predictions)
        self.node_classifier = nn.Sequential(
            nn.Linear(gat_hidden, fc_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, num_classes)
        )
        
    def forward_single_graph(self, data):
        """
        Forward pass for a single graph
        
        Args:
            data: PyG Data object
        
        Returns:
            Node embeddings and predictions
        """
        x = data.x
        edge_index = data.edge_index
        edge_attr = getattr(data, 'edge_attr', None)
        
        # Handle empty graphs
        if x.size(0) == 0:
            return None, None
        
        # Spatial encoding
        node_embeddings = self.spatial_encoder(x, edge_index, edge_attr)
        
        # Node-level predictions
        node_logits = self.node_classifier(node_embeddings)
        
        return node_embeddings, node_logits
    
    def forward(self, graph_sequence, return_attention=False):
        """
        Forward pass for a sequence of graphs
        
        Args:
            graph_sequence: List of PyG Data objects (temporal sequence)
            return_attention: Whether to return attention weights
        
        Returns:
            predictions: Classification predictions
            node_predictions: Node-level predictions for last graph
        """
        if not graph_sequence:
            return None, None
        
        # Process each graph in the sequence
        temporal_embeddings = []
        last_node_logits = None
        
        for t, graph in enumerate(graph_sequence):
            node_emb, node_logits = self.forward_single_graph(graph)
            
            if node_emb is not None:
                # Global pooling to get graph-level embedding
                graph_emb = torch.mean(node_emb, dim=0, keepdim=True)  # [1, gat_hidden]
                temporal_embeddings.append(graph_emb)
                last_node_logits = node_logits
        
        if not temporal_embeddings:
            return None, None
        
        # Stack temporal embeddings [1, T, gat_hidden]
        temporal_input = torch.stack(temporal_embeddings, dim=1)
        
        # Temporal encoding
        temporal_output, _ = self.temporal_encoder(temporal_input)
        
        # Use last time step for classification
        final_embedding = temporal_output[:, -1, :]  # [1, gru_hidden]
        
        # Graph-level classification
        graph_logits = self.classifier(final_embedding)
        
        return graph_logits, last_node_logits
    
    def forward_batch(self, batch_data):
        """
        Forward pass for batched graph data
        
        Args:
            batch_data: Batched PyG data
        
        Returns:
            Node-level predictions
        """
        x = batch_data.x
        edge_index = batch_data.edge_index
        batch = batch_data.batch
        
        # Spatial encoding
        node_embeddings = self.spatial_encoder(x, edge_index)
        
        # Node-level predictions
        node_logits = self.node_classifier(node_embeddings)
        
        return node_logits, node_embeddings
    
    def predict(self, graph_sequence, threshold=0.5):
        """
        Make predictions with probability threshold
        """
        self.eval()
        with torch.no_grad():
            graph_logits, node_logits = self.forward(graph_sequence)
            
            if graph_logits is not None:
                graph_probs = F.softmax(graph_logits, dim=-1)
                graph_preds = (graph_probs[:, 1] > threshold).long()
            else:
                graph_preds = None
            
            if node_logits is not None:
                node_probs = F.softmax(node_logits, dim=-1)
                node_preds = (node_probs[:, 1] > threshold).long()
            else:
                node_preds = None
        
        return graph_preds, node_preds


class STGATClassifier(nn.Module):
    """
    Simplified ST-GAT for batch processing
    Processes individual graphs with spatial attention
    """
    
    def __init__(self, input_dim, num_classes=2, hidden_dim=128, heads=4, dropout=0.3):
        super(STGATClassifier, self).__init__()
        
        # GAT layers
        self.gat1 = GATConv(input_dim, hidden_dim, heads=heads, dropout=dropout, concat=True)
        self.gat2 = GATConv(hidden_dim * heads, hidden_dim, heads=heads, dropout=dropout, concat=True)
        self.gat3 = GATConv(hidden_dim * heads, hidden_dim, heads=1, dropout=dropout, concat=False)
        
        # Layer norms
        self.ln1 = nn.LayerNorm(hidden_dim * heads)
        self.ln2 = nn.LayerNorm(hidden_dim * heads)
        self.ln3 = nn.LayerNorm(hidden_dim)
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
        self.dropout = dropout
        
    def forward(self, x, edge_index, batch=None):
        """
        Forward pass
        
        Args:
            x: Node features
            edge_index: Edge connectivity
            batch: Batch assignment for nodes
        
        Returns:
            Node-level logits
        """
        # GAT layer 1
        x = self.gat1(x, edge_index)
        x = self.ln1(x)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # GAT layer 2
        x = self.gat2(x, edge_index)
        x = self.ln2(x)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # GAT layer 3
        x = self.gat3(x, edge_index)
        x = self.ln3(x)
        x = F.elu(x)
        
        # Classification
        logits = self.classifier(x)
        
        return logits


def create_model(input_dim, model_type='stgat', **kwargs):
    """
    Factory function to create models
    
    Args:
        input_dim: Input feature dimension
        model_type: 'stgat' or 'simple'
    
    Returns:
        Initialized model
    """
    if model_type == 'stgat':
        model = SpatioTemporalGAT(input_dim=input_dim, **kwargs)
    else:
        model = STGATClassifier(input_dim=input_dim, **kwargs)
    
    return model.to(DEVICE)


if __name__ == "__main__":
    # Test model creation
    input_dim = 77  # Typical number of features
    
    # Test simple classifier
    model = STGATClassifier(input_dim=input_dim)
    print(f"STGATClassifier created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Test with dummy data
    x = torch.randn(100, input_dim)
    edge_index = torch.randint(0, 100, (2, 500))
    
    logits = model(x, edge_index)
    print(f"Output shape: {logits.shape}")
