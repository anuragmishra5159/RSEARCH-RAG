"""
Multi-Task GNN Model — RSEARCH-GNN-RAG
Simultaneously performs Link Prediction and Node Regression (Citation Forecasting).
Uses Feature Fusion (Skip Connections) to mitigate over-smoothing of SciBERT text embeddings.
"""
import torch
import torch.nn as nn
from torch_geometric.nn import SAGEConv

class MultiTaskGNN(nn.Module):
    def __init__(self, in_channels, hidden_channels=256, dropout=0.3):
        super(MultiTaskGNN, self).__init__()
        
        # SAGE message passing layers
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        
        # NORMALIZATION: Ensuring balanced contributions before feature fusion
        self.norm = nn.LayerNorm(hidden_channels)
        
        # FEATURE FUSION: Concatenate the raw input features with the GNN output
        fused_dim = in_channels + hidden_channels

        # HEAD 1: Link Prediction (Edge classification)
        self.link_pred_head = nn.Sequential(
            nn.Linear(fused_dim * 2, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.BatchNorm1d(hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_channels // 2, 1)
        )

        # HEAD 2: Node Regression (Citation forecasting)
        self.node_reg_head = nn.Sequential(
            nn.Linear(fused_dim, hidden_channels // 2),
            nn.BatchNorm1d(hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_channels // 2, 1)
        )
        
        # INITIALIZATION: Xavier Uniform for improved stability
        self.reset_parameters()

    def reset_parameters(self):
        """Explicit weight initialization for better convergence."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode(self, x, edge_index):
        """Pass messages with RESIDUAL connections, then FUSE with original features."""
        # Layer 1
        z1 = self.conv1(x, edge_index)
        z1 = self.relu(z1)
        z1 = self.dropout(z1)
        
        # Layer 2
        z2 = self.conv2(z1, edge_index)
        z2 = self.relu(z2)
        z2 = self.dropout(z2)
        
        # RESIDUAL CONNECTION: Mitigates over-smoothing
        z = z1 + z2
        
        # LayerNorm: Balance structural vs semantic scales
        z = self.norm(z)
        
        # Feature Fusion (Skip Connection)
        # Binds the structural embedding (z) with the flawless semantic embedding (x)
        fused_z = torch.cat([x, z], dim=-1)
        return fused_z

    def forward(self, x, message_edge_index, predict_edge_index):
        """
        1. Encodes nodes explicitly retaining original features
        2. Outputs link prediction logits for predict_edge_index
        3. Outputs regression scores for ALL nodes
        """
        # Node embeddings containing BOTH graph structure and raw semantics
        fused_z = self.encode(x, message_edge_index)

        # -- Multi-Task Head 1: Link Prediction --
        src_features = fused_z[predict_edge_index[0]]
        dst_features = fused_z[predict_edge_index[1]]
        edge_features = torch.cat([src_features, dst_features], dim=-1)
        link_logits = self.link_pred_head(edge_features).squeeze(-1)

        # -- Multi-Task Head 2: Citation Node Regression --
        node_preds = self.node_reg_head(fused_z).squeeze(-1)

        return link_logits, node_preds
 