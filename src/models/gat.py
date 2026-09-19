"""
GAT Link Predictor Model — RSEARCH-GNN-RAG
A Graph Attention Network that predicts if a citation exists between two papers
by attending to neighborhood features with learned weights.
"""
import torch
import torch.nn as nn
from torch_geometric.nn import GATConv

class GATLinkPredictor(nn.Module):
    def __init__(self, in_channels, hidden_channels=128, heads=4, dropout=0.3):
        super(GATLinkPredictor, self).__init__()
        
        # 2-layer GAT
        # Note: output of GATConv is hidden_channels * heads
        self.conv1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        
        # Second layer concatenates heads = False (averages them) to keep dimensions manageable
        self.conv2 = GATConv(hidden_channels * heads, hidden_channels, heads=1, concat=False, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

        # Link prediction head (takes concatenated embeddings)
        # Input to MLP is hidden_channels * 2 (since concat=False on conv2, it outputs hidden_channels)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.BatchNorm1d(hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(hidden_channels // 2, 1)
        )

    def encode(self, x, edge_index):
        """Aggregate neighborhood features through the graph to get node embeddings."""
        x = self.conv1(x, edge_index)
        x = self.relu(x)
        x = self.dropout(x)
        
        x = self.conv2(x, edge_index)
        return x

    def forward(self, x, message_edge_index, predict_edge_index):
        """
        x: Node feature matrix
        message_edge_index: Edges used for neighborhood aggregation
        predict_edge_index: Edges we actually want to score/predict
        """
        # Encode nodes using GAT
        z = self.encode(x, message_edge_index)

        # Extract node pairs to predict
        src_features = z[predict_edge_index[0]]
        dst_features = z[predict_edge_index[1]]

        # Concatenate and pass through MLP
        edge_features = torch.cat([src_features, dst_features], dim=-1)
        return self.mlp(edge_features).squeeze(-1)
