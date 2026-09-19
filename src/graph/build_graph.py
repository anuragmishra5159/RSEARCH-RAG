"""
Graph Builder — RSEARCH-GNN-RAG
Constructs PyTorch Geometric Data object from DB + saved embeddings.
Output: PyG Data(x, edge_index) saved as graph_data.pt
"""

import numpy as np
import torch
from torch_geometric.data import Data
from src.db.postgres import get_connection
import os

DATA_DIR = "src/embeddings/data"
GRAPH_PATH = os.path.join(DATA_DIR, "graph_data.pt")


def build_pyg_graph():
    # Load embeddings and paper_ids
    embeddings = np.load(os.path.join(DATA_DIR, "embeddings.npy")).astype("float32")
    paper_ids = np.load(os.path.join(DATA_DIR, "paper_ids.npy"), allow_pickle=True)
    paper_to_idx = {pid: i for i, pid in enumerate(paper_ids)}
    N = len(paper_ids)
    print(f"📄 Papers (nodes): {N:,}")

    # Fetch ALL citation metadata into a dictionary
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("SELECT paper_id, citation_count, year FROM papers WHERE abstract IS NOT NULL;")
    rows = cur.fetchall()

    # Create mapping dict to ensure feature alignment with paper_ids array
    metadata_map = {r[0]: {"citations": r[1] or 0, "year": r[2] or 2020} for r in rows}

    # Construct ordered arrays tracking the exact sequence of `paper_ids.npy`
    citation_counts = np.zeros(N, dtype="float32")
    years = np.full(N, 2020, dtype="float32")
    
    for i, pid in enumerate(paper_ids):
        if pid in metadata_map:
            citation_counts[i] = metadata_map[pid]["citations"]
            years[i] = metadata_map[pid]["year"]

    # Normalize: log(1 + citation_count)
    norm_citations = np.log1p(citation_counts).reshape(-1, 1)

    # Normalize year to [0, 1]
    min_year, max_year = years.min(), years.max()
    norm_years = ((years - min_year) / (max_year - min_year + 1e-6)).reshape(-1, 1)

    # Feature matrix: (N, 770) = 768 SciBERT + 1 citation + 1 year. 
    # NOW FULLY ALIGNED WITH FAISS IDENTIFIERS.
    X = np.concatenate([embeddings, norm_citations, norm_years], axis=1)
    print(f"✅ Feature matrix X: {X.shape}")

    # Build internal citation edges
    cur.execute("""
        SELECT citing_paper_id, cited_paper_id FROM citations
        WHERE citing_paper_id = ANY(%s) AND cited_paper_id = ANY(%s);
    """, (list(paper_ids), list(paper_ids)))

    edges = cur.fetchall()
    cur.close()
    conn.close()

    # Fast O(E) set lookup instead of O(N^2) loops
    edge_src = []
    edge_dst = []
    
    for src, dst in edges:
        # Dictionary lookup is instantaneous
        if src in paper_to_idx and dst in paper_to_idx:
            edge_src.append(paper_to_idx[src])
            edge_dst.append(paper_to_idx[dst])

    edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    x = torch.tensor(X, dtype=torch.float)
    print(f"✅ Edge index: {edge_index.shape}  ({edge_index.shape[1]:,} edges)")

    # Build PyG Data object
    data = Data(x=x, edge_index=edge_index)
    data.paper_ids = paper_ids  # store for reference

    torch.save(data, GRAPH_PATH)
    print(f"✅ PyG graph saved → {GRAPH_PATH}")

    return data


if __name__ == "__main__":
    build_pyg_graph()
