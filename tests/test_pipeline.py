"""
Test Script for RSEARCH-GNN-RAG Progress (Phase 1-7)
Validates the entire pipeline:
1. Embeds a raw text query using SciBERT
2. Retrieves the Top-K most similar papers using FAISS
3. Uses the Multi-Task GNN to predict citation links between the retrieved papers
4. Uses the Multi-Task GNN to forecast the citation influence of those papers
"""
import torch
import numpy as np
import faiss
import os
import json
from transformers import AutoTokenizer, AutoModel
from src.db.postgres import get_connection
from src.models.dataset import load_and_split_data
from src.models.multitask_gnn import MultiTaskGNN

# Paths
DATA_DIR = "src/embeddings/data"
FAISS_INDEX_PATH = os.path.join(DATA_DIR, "faiss_index.bin")
MAPPING_PATH = os.path.join(DATA_DIR, "paper_ids.npy")
GNN_MODEL_PATH = "src/models/multitask_best.pt"

def load_components():
    print("📦 Loading FAISS Index...")
    index = faiss.read_index(FAISS_INDEX_PATH)
    
    print("📦 Loading Paper Mapping...")
    mapping = np.load(MAPPING_PATH, allow_pickle=True).tolist()
        
    print("📦 Loading SciBERT...")
    tokenizer = AutoTokenizer.from_pretrained("allenai/scibert_scivocab_uncased")
    scibert = AutoModel.from_pretrained("allenai/scibert_scivocab_uncased")
    scibert.eval()
    
    print("📦 Loading Multi-Task GNN...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = load_and_split_data()
    full_x = data['x'].to(device)
    
    # Strip target citation count (idx 768)
    x_input = torch.cat([full_x[:, :768], full_x[:, 769:]], dim=1)
    in_channels = x_input.size(1)
    
    gnn = MultiTaskGNN(in_channels=in_channels, hidden_channels=256).to(device)
    gnn.load_state_dict(torch.load(GNN_MODEL_PATH))
    gnn.eval()
    
    # We need the full graph dictionary to know which node ID maps to which PyG index
    # PyG index matches the order in mapping
    paper_id_to_pyg_idx = {pid: i for i, pid in enumerate(mapping)}
    pyg_idx_to_paper_id = {i: pid for i, pid in enumerate(mapping)}
    
    return tokenizer, scibert, index, mapping, gnn, x_input, paper_id_to_pyg_idx, pyg_idx_to_paper_id, device, data['train_pos'].to(device)


def embed_query(query, tokenizer, model):
    tokens = tokenizer(
        query,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt"
    )
    with torch.no_grad():
        output = model(**tokens)
    # Use CLS token embedding
    embedding = output.last_hidden_state[:, 0, :].numpy()
    return embedding


def fetch_paper_metadata(paper_ids):
    conn = get_connection()
    cur = conn.cursor()
    
    format_strings = ','.join(['%s'] * len(paper_ids))
    cur.execute(f"SELECT paper_id, title, year, citation_count FROM papers WHERE paper_id IN ({format_strings})", tuple(paper_ids))
    
    results = cur.fetchall()
    cur.close()
    conn.close()
    
    meta = {}
    for row in results:
        meta[row[0]] = {
            "title": row[1],
            "year": row[2],
            "citations": row[3]
        }
    return meta


def test_pipeline(query, k=5):
    print(f"\n==================================================")
    print(f" 🔍 RUNNING PIPELINE TEST")
    print(f" Query: '{query}'")
    print(f"==================================================\n")
    
    tokenizer, scibert, index, mapping, gnn, x_input, pid_to_idx, idx_to_pid, device, train_edges = load_components()
    
    # 1. Embed Query
    query_emb = embed_query(query, tokenizer, scibert)
    
    # 2. FAISS Search
    distances, indices = index.search(query_emb, k)
    
    print("\n📚 TOP 5 FOUND PAPERS (FAISS):")
    retrieved_pids = []
    retrieved_pyg_indices = []
    
    for i, idx in enumerate(indices[0]):
        if idx != -1: # Valid hit
            pid = mapping[idx]
            retrieved_pids.append(pid)
            retrieved_pyg_indices.append(idx)
            
    # Fetch clean metadata for display
    metadata = fetch_paper_metadata(retrieved_pids)
    
    for i, pid in enumerate(retrieved_pids):
        title = metadata[pid]["title"]
        year = metadata[pid]["year"]
        dist = distances[0][i]
        print(f"  {i+1}. [{year}] {title[:70]}... (Dist: {dist:.2f})")
        
        
    print("\n🧠 RUNNING MULTI-TASK GNN ON RETRIEVED PAPERS:")
    # We want to ask the GNN two things:
    # 1. Does Paper A cite Paper B among these 5? (Link Prediction)
    # 2. What is the predicted network influence of these 5? (Node Regression)
    
    with torch.no_grad():
        # First, generate all node embeddings for the whole graph with GNN + Skip Connection
        fused_embeddings = gnn.encode(x_input, train_edges)
        
        # --- TASK 2: Node Regression (Influence Forecasting) ---
        all_reg_preds = gnn.node_reg_head(fused_embeddings).squeeze(-1)
        
        print(f"\n  [Task 2: Node Influence Regression]")
        for pid, py_idx in zip(retrieved_pids, retrieved_pyg_indices):
            actual_cites = metadata[pid]["citations"]
            predicted_influence = all_reg_preds[py_idx].item()
            title = metadata[pid]["title"]
            
            # The model predicts normalized citations. We can't perfectly un-normalize without the original max 
            # (which was ~32k in build_graph.py), but we can see relative influence.
            print(f"    - {title[:40]:<40} | Actual Cites: {actual_cites:<4} | GNN Score: {predicted_influence:.4f}")
            

        # --- TASK 1: Link Prediction (Citations between these 5) ---
        print(f"\n  [Task 1: Link Prediction (Citation Suggestions)]")
        # Generate all pairs
        pairs = []
        for i in range(len(retrieved_pyg_indices)):
            for j in range(len(retrieved_pyg_indices)):
                if i != j:
                    pairs.append((retrieved_pyg_indices[i], retrieved_pyg_indices[j]))
                    
        if len(pairs) > 0:
            pred_edges = torch.tensor(pairs, dtype=torch.long).t().to(device)
            
            # Construct edge features
            src_feats = fused_embeddings[pred_edges[0]]
            dst_feats = fused_embeddings[pred_edges[1]]
            edge_feats = torch.cat([src_feats, dst_feats], dim=-1)
            
            logits = gnn.link_pred_head(edge_feats).squeeze(-1)
            probs = torch.sigmoid(logits).cpu().numpy()
            
            found_links = False
            for p_idx, (src_idx, dst_idx) in enumerate(pairs):
                prob = probs[p_idx]
                if prob > 0.8: # High confidence
                    found_links = True
                    src_title = metadata[idx_to_pid[src_idx]]["title"]
                    dst_title = metadata[idx_to_pid[dst_idx]]["title"]
                    print(f"    🔗 GNN predicts {src_title[:30]}... --> CITES --> {dst_title[:30]}... (Conf: {prob:.1%})")
                    
            if not found_links:
                print("    No strong citation links predicted between these 5 specific papers.")
        
    print("\n✅ PIPELINE TEST COMPLETE\n")

if __name__ == "__main__":
    # Test with a Computer Science / AI query typical of a user
    test_pipeline("Graph Convolutional Networks for semi-supervised classification")
