"""
SciBERT Embedding Generator — RSEARCH-GNN-RAG
Generates 768-dim embeddings for each paper abstract using SciBERT.
Saves: embeddings.npy, paper_ids.npy
"""

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from src.db.postgres import get_connection
import os

MODEL_NAME = "allenai/scibert_scivocab_uncased"
BATCH_SIZE = 32
SAVE_DIR = "src/embeddings/data"


def get_scibert_embedding(texts, tokenizer, model, device):
    """Generate Mean-Pooled + L2 Normalized embeddings for semantic search."""
    inputs = tokenizer(
        texts,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    # Mean Pooling: Average all token embeddings (excluding padding)
    attention_mask = inputs['attention_mask']
    last_hidden_state = outputs.last_hidden_state
    
    # Mask out padding tokens
    # mask = [batch, seq, 1]
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    sum_embeddings = torch.sum(last_hidden_state * mask, 1)
    sum_mask = torch.clamp(mask.sum(1), min=1e-9)
    mean_embeddings = sum_embeddings / sum_mask
    
    # L2 Normalization for Cosine Similarity support in FAISS
    norm_embeddings = torch.nn.functional.normalize(mean_embeddings, p=2, dim=1)
    
    return norm_embeddings.cpu().numpy()


def generate_embeddings():
    os.makedirs(SAVE_DIR, exist_ok=True)

    # Load device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥  Device: {device}")

    # Load SciBERT
    print(f"📥 Loading SciBERT model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()
    print("✅ SciBERT loaded")

    # Fetch papers from DB
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT paper_id, abstract FROM papers WHERE abstract IS NOT NULL ORDER BY paper_id;")
    rows = cur.fetchall()
    cur.close()
    conn.close()

    paper_ids = [r[0] for r in rows]
    abstracts = [r[1] for r in rows]
    N = len(paper_ids)
    print(f"📄 Papers to embed: {N:,}")

    all_embeddings = []
    for i in range(0, N, BATCH_SIZE):
        batch_texts = abstracts[i: i + BATCH_SIZE]
        batch_embs = get_scibert_embedding(batch_texts, tokenizer, model, device)
        all_embeddings.append(batch_embs)

        if (i // BATCH_SIZE + 1) % 10 == 0:
            done = min(i + BATCH_SIZE, N)
            print(f"  Embedded {done}/{N} papers...")

    embeddings = np.vstack(all_embeddings).astype("float32")  # (N, 768)

    # Save
    np.save(os.path.join(SAVE_DIR, "embeddings.npy"), embeddings)
    np.save(os.path.join(SAVE_DIR, "paper_ids.npy"), np.array(paper_ids))

    print(f"\n✅ Embeddings saved → {SAVE_DIR}/embeddings.npy  shape: {embeddings.shape}")
    print(f"✅ Paper IDs saved  → {SAVE_DIR}/paper_ids.npy   count: {len(paper_ids)}")
    return embeddings, paper_ids


if __name__ == "__main__":
    generate_embeddings()
