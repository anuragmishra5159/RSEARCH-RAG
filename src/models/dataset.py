"""
Dataset Splitting & Training Tools — RSEARCH-GNN-RAG
Splits graph edges into Train/Val/Test for link prediction.
"""
import torch
import numpy as np
import os

DATA_DIR = "src/embeddings/data"
GRAPH_PATH = os.path.join(DATA_DIR, "graph_data.pt")


def load_and_split_data(test_ratio=0.1, val_ratio=0.1):
    """
    Loads graph_data.pt and splits edges into train/val/test disjoint sets.
    Generates negative samples for each split.
    """
    CACHE_PATH = os.path.join(DATA_DIR, "dataset_splits.pt")

    if not os.path.exists(GRAPH_PATH):
        raise FileNotFoundError(f"{GRAPH_PATH} missing. Run 'python -m src.graph.build_graph' first.")

    # Check if cache exists and is newer than the graph data
    if os.path.exists(CACHE_PATH):
        # Comparison of modification times
        if os.path.getmtime(CACHE_PATH) > os.path.getmtime(GRAPH_PATH):
            print("Loading cached Dataset Splits (Hard Negatives already mined)...")
            return torch.load(CACHE_PATH)

    data = torch.load(GRAPH_PATH)
    print(f"Loaded PyG Graph: {data.num_nodes} nodes, {data.num_edges} edges")

    # PyG edge_index is shape (2, num_edges)
    num_edges = data.num_edges
    all_edges = data.edge_index.t().numpy()

    # Shuffle edges for random splitting
    indices = np.random.permutation(num_edges)
    
    test_size = int(num_edges * test_ratio)
    val_size = int(num_edges * val_ratio)
    train_size = num_edges - (test_size + val_size)

    train_idx = indices[:train_size]
    val_idx = indices[train_size:train_size + val_size]
    test_idx = indices[train_size + val_size:]

    # Helper to build HARD negative edges
    def sample_hard_negative_edges(num_samples, num_nodes, pos_edge_set, features):
        print(f"    Mining {num_samples} hard negatives...")
        neg_edges = []
        
        # We only care about the SciBERT embeddings (first 768 dims) for similarity
        embeddings = features[:, :768]
        # Normalize embeddings for cosine similarity
        embeddings = embeddings / torch.norm(embeddings, dim=1, keepdim=True).clamp(min=1e-8)
        
        # We will iterate through random source nodes, find their most similar nodes,
        # and pick a highly similar node that it doesn't actually cite.
        # We will iterate through random source nodes, find their most similar nodes,
        # and pick a highly similar node that it doesn't actually cite.
        max_tries = num_samples * 10
        tries = 0
        while len(neg_edges) < num_samples and tries < max_tries:
            tries += 1
            u = np.random.randint(0, num_nodes)
            
            # Compute cosine similarity of u with all other nodes
            u_emb = embeddings[u].unsqueeze(0)
            sims = torch.mm(u_emb, embeddings.t()).squeeze(0)
            
            # We want nodes with high similarity. 
            # Sort by similarity descending
            # topk is relatively fast on CPU for 1500 nodes
            top_k_vals, top_k_indices = torch.topk(sims, k=min(50, num_nodes))
            
            # Pick a random node from the top similar (excluding self)
            found = False
            for v_tensor in top_k_indices[1:]:
                v = v_tensor.item()
                if (u, v) not in pos_edge_set and (u, v) not in neg_edges:
                    neg_edges.append((u, v))
                    pos_edge_set.add((u, v))
                    found = True
                    break
                    
            if not found:
                # Fallback to random
                v = np.random.randint(0, num_nodes)
                if u != v and (u, v) not in pos_edge_set:
                    neg_edges.append((u, v))
                    pos_edge_set.add((u, v))
                    
        return np.array(neg_edges)

    print("🔄 Generating Train/Val/Test splits + HARD Negative samples...")
    # Convert all edges to a set for fast lookup
    train_edges = all_edges[train_idx]
    val_edges = all_edges[val_idx]
    test_edges = all_edges[test_idx]
    
    existing_edges = set([tuple(e) for e in all_edges])

    neg_train_edges = sample_hard_negative_edges(len(train_edges), data.num_nodes, existing_edges, data.x)
    neg_val_edges = sample_hard_negative_edges(len(val_edges), data.num_nodes, existing_edges, data.x)
    neg_test_edges = sample_hard_negative_edges(len(test_edges), data.num_nodes, existing_edges, data.x)

    # Package them up
    # Positive labels = 1.0, Negative labels = 0.0
    splits = {
        'train_pos': torch.tensor(train_edges.T, dtype=torch.long),
        'train_neg': torch.tensor(neg_train_edges.T, dtype=torch.long),
        'val_pos': torch.tensor(val_edges.T, dtype=torch.long),
        'val_neg': torch.tensor(neg_val_edges.T, dtype=torch.long),
        'test_pos': torch.tensor(test_edges.T, dtype=torch.long),
        'test_neg': torch.tensor(neg_test_edges.T, dtype=torch.long),
        'x': data.x
    }
    
    print(f"📊 Training   : {len(train_edges)} pos | {len(neg_train_edges)} neg")
    print(f"📊 Validation : {len(val_edges)} pos | {len(neg_val_edges)} neg")
    print(f"📊 Testing    : {len(test_edges)} pos | {len(neg_test_edges)} neg")

    # Save to cache
    torch.save(splits, CACHE_PATH)
    print(f"💾 Dataset Splits cached → {CACHE_PATH}")

    return splits


if __name__ == "__main__":
    load_and_split_data()
