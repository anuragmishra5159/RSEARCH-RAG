"""
GCN Link Predictor Model — RSEARCH-GNN-RAG
A Graph Convolutional Network that predicts if a citation exists between two papers
by passing messages across the existing graph structure.
"""
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv

class GCNLinkPredictor(nn.Module):
    def __init__(self, in_channels, hidden_channels=256, dropout=0.3):
        super(GCNLinkPredictor, self).__init__()
        
        # 2-layer GCN
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

        # Link prediction head (takes concatenated embeddings)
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
        """Pass messages through the graph to get node embeddings."""
        x = self.conv1(x, edge_index)
        x = self.relu(x)
        x = self.dropout(x)
        
        x = self.conv2(x, edge_index)
        return x

    def forward(self, x, message_edge_index, predict_edge_index):
        """
        x: Node feature matrix 
        message_edge_index: Edges used for message passing (usually train_pos)
        predict_edge_index: Edges we actually want to score/predict (train/val/test pos+neg)
        """
        # Encode nodes using the message passing graph
        z = self.encode(x, message_edge_index)

        # Extract node pairs to predict
        src_features = z[predict_edge_index[0]]
        dst_features = z[predict_edge_index[1]]

        # Concatenate and pass through MLP
        edge_features = torch.cat([src_features, dst_features], dim=-1)
        return self.mlp(edge_features).squeeze(-1)
