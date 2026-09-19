"""
FFN Baseline Model — RSEARCH-GNN-RAG
A standard Feed-Forward Network that predicts if a citation exists between two papers
using only their concatenated node features (ignores graph structure).
"""
import torch
import torch.nn as nn

class FFNLinkPredictor(nn.Module):
    def __init__(self, in_channels, hidden_channels=256, dropout=0.3):
        super(FFNLinkPredictor, self).__init__()
        
        # Link prediction takes concatenated features from both nodes:
        # Input size = in_channels * 2
        self.mlp = nn.Sequential(
            nn.Linear(in_channels * 2, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.BatchNorm1d(hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_channels // 2, 1)
        )

    def forward(self, x, edge_label_index):
        """
        x: Node feature matrix of shape (num_nodes, in_channels)
        edge_label_index: The edges we want to predict (2, num_edges)
        """
        # Extract features for the source nodes and destination nodes
        src_features = x[edge_label_index[0]]
        dst_features = x[edge_label_index[1]]

        # Concatenate them
        edge_features = torch.cat([src_features, dst_features], dim=-1)

        # Predict probability of edge existence
        return self.mlp(edge_features).squeeze(-1)
