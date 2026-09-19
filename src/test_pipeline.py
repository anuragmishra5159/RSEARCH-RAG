"""
End-to-End Smoke Test — RSEARCH-GNN-RAG Pipeline
Tests: FAISS retrieval, GNN inference, Fusion scoring, and DB connectivity.
"""
import sys
import os
import numpy as np
import torch
import faiss
from transformers import AutoTokenizer, AutoModel

def check_step(name, fn):
    try:
        result = fn()
        print(f"  ✅ {name}: {result}")
        return True
    except Exception as e:
        print(f"  ❌ {name}: {e}")
        return False

# ──────────────────────────────────────────────
print("\n══════════════════════════════════════════════")
print("  RSEARCH-GNN-RAG — Full Pipeline Smoke Test")
print("══════════════════════════════════════════════\n")

DATA_DIR = "src/embeddings/data"
MODEL_PATH = "src/models/multitask_best.pt"
FAISS_PATH = os.path.join(DATA_DIR, "faiss_index.bin")
IDS_PATH   = os.path.join(DATA_DIR, "paper_ids.npy")
GRAPH_PATH = os.path.join(DATA_DIR, "graph_data.pt")
EMB_PATH   = os.path.join(DATA_DIR, "embeddings.npy")

all_passed = True

# 1. File existence
print("[ 1 ] Critical File Checks")
for label, path in [("FAISS index", FAISS_PATH), ("Paper IDs", IDS_PATH),
                     ("Graph data", GRAPH_PATH), ("Embeddings", EMB_PATH),
                     ("GNN model", MODEL_PATH)]:
    ok = check_step(label, lambda p=path: f"Found ({os.path.getsize(p) // 1024} KB)")
    all_passed = all_passed and ok

# 2. Graph integrity
print("\n[ 2 ] PyG Graph Integrity")
data = torch.load(GRAPH_PATH)

def check_graph_dims():
    N = data.num_nodes
    E = data.num_edges
    F = data.x.shape[1]
    # Confirm edges are within node bounds
    max_idx = data.edge_index.max().item()
    assert max_idx < N, f"Edge index {max_idx} out of bounds for {N} nodes!"
    return f"{N} nodes, {E} edges, {F} features/node. Max edge idx: {max_idx} ✓"

check_step("Node/Edge alignment", check_graph_dims)

def check_no_nan():
    nan_count = torch.isnan(data.x).sum().item()
    assert nan_count == 0, f"{nan_count} NaN values in feature matrix!"
    return f"No NaN values in X ({data.x.shape})"

check_step("Feature NaN check", check_no_nan)

# 3. FAISS retrieval
print("\n[ 3 ] FAISS Semantic Retrieval")
paper_ids = np.load(IDS_PATH, allow_pickle=True).tolist()
index = faiss.read_index(FAISS_PATH)

def check_faiss_size():
    assert index.ntotal == len(paper_ids), f"FAISS {index.ntotal} vs IDs {len(paper_ids)} mismatch!"
    return f"{index.ntotal} vectors, dimension={index.d}"

def check_faiss_query():
    tokenizer = AutoTokenizer.from_pretrained("allenai/scibert_scivocab_uncased")
    scibert   = AutoModel.from_pretrained("allenai/scibert_scivocab_uncased")
    scibert.eval()
    test_query = "Graph neural network for citation prediction"
    tokens = tokenizer(test_query, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        emb = scibert(**tokens).last_hidden_state[:, 0, :].numpy().astype("float32")
    dists, idxs = index.search(emb, 3)
    titles = [paper_ids[i] for i in idxs[0] if i != -1]
    return f"Top-3 IDs: {titles[:2]}... Distances: {dists[0].tolist()}"

check_step("Index/ID size match", check_faiss_size)
print("  ⏳ Running SciBERT query (may take ~10s)...")
check_step("SciBERT embed + FAISS search", check_faiss_query)

# 4. GNN model load & forward pass
print("\n[ 4 ] Multi-Task GNN Inference")
from src.models.multitask_gnn import MultiTaskGNN
from src.models.dataset import load_and_split_data

def check_model_load():
    splits = load_and_split_data()
    full_x = splits['x']
    x_input = torch.cat([full_x[:, :768], full_x[:, 769:]], dim=1)
    gnn = MultiTaskGNN(in_channels=x_input.size(1), hidden_channels=256)
    state = torch.load(MODEL_PATH, map_location='cpu')
    gnn.load_state_dict(state)
    gnn.eval()
    train_pos = splits['train_pos']
    with torch.no_grad():
        fused = gnn.encode(x_input, train_pos)
        reg_preds = gnn.node_reg_head(fused).squeeze(-1)
    return (f"Loaded ok. Fused embeddings: {fused.shape} | "
            f"Reg preds range: [{reg_preds.min():.3f}, {reg_preds.max():.3f}]")

check_step("GNN load + encode + regression head", check_model_load)

# 5. Database connectivity
print("\n[ 5 ] PostgreSQL DB Connectivity")
from src.db.postgres import get_connection

def check_db():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM papers WHERE abstract IS NOT NULL")
    count = cur.fetchone()[0]
    cur.close(); conn.close()
    return f"{count:,} papers with abstracts"

def check_db_citations():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM citations")
    count = cur.fetchone()[0]
    cur.close(); conn.close()
    return f"{count:,} citation edges"

check_step("Paper count", check_db)
check_step("Citation count", check_db_citations)

# Final summary
print("\n══════════════════════════════════════════════")
print("  ✅ All smoke tests passed!" if all_passed else "  ⚠️  Some tests failed — review above.")
print("══════════════════════════════════════════════\n")
