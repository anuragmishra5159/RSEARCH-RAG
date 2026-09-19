"""
FAISS Index Builder & Query Tool — RSEARCH-GNN-RAG
Builds a FAISS L2 index from SciBERT embeddings.
Saves: faiss_index.bin
"""

import faiss
import numpy as np
import os

DATA_DIR = "src/embeddings/data"
INDEX_PATH = os.path.join(DATA_DIR, "faiss_index.bin")


def build_index():
    """Build FAISS L2 index from saved embeddings."""
    embeddings = np.load(os.path.join(DATA_DIR, "embeddings.npy")).astype("float32")
    paper_ids = np.load(os.path.join(DATA_DIR, "paper_ids.npy"), allow_pickle=True)

    N, D = embeddings.shape
    print(f"📦 Building FAISS index: {N:,} vectors of dimension {D}")

    index = faiss.IndexFlatL2(D)
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)
    print(f"✅ FAISS index saved → {INDEX_PATH}  ({index.ntotal:,} vectors)")
    return index, paper_ids


def query_index(query_embedding, k=100):
    """
    Query FAISS index with a pre-computed embedding.
    Returns top-k (distances, paper_ids).
    """
    index = faiss.read_index(INDEX_PATH)
    paper_ids = np.load(os.path.join(DATA_DIR, "paper_ids.npy"), allow_pickle=True)

    query = np.array(query_embedding, dtype="float32").reshape(1, -1)
    distances, indices = index.search(query, k)

    results = [(paper_ids[i], float(distances[0][rank])) for rank, i in enumerate(indices[0])]
    return results


if __name__ == "__main__":
    build_index()
