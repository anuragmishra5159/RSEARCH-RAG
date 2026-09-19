# Technical System Specification: RSEARCH-GNN-RAG

This document defines the **ground truth** implementation of the RSEARCH-GNN-RAG project. It maps the conceptual architecture directly to the source code parameters.

---

## 1. The Data Feature Plane (`src/models/dataset.py`)
*   **Total Input Dimension:** **770**
    *   **Indices [0:767]:** SciBERT `[CLS]` vector (768-dim) from `allenai/scibert_scivocab_uncased`.
    *   **Index [768]:** Log-normalized citation count: `log(1 + citations)`. 
    *   **Index [769]:** Min-max normalized publication year (2021–2024 range).
*   **The "Cheating" Defense:** Column 768 is **explicitly stripped** from the input matrix during training (`main.py:L77`) and replaced with the year to ensure the regression head isn't training on its own input.

---

## 2. Multi-Task Fusion GNN Architecture (`src/models/multitask_gnn.py`)
*   **Message Passing Layer 1:** `SAGEConv(770, 256)` + ReLU + 0.3 Dropout.
*   **Message Passing Layer 2:** `SAGEConv(256, 128)`.
*   **The Residual Connection:** `z = z1 + z2` (Summation of both convolution outputs).
*   **The "Skip" Fusion:** `torch.cat([x, z], dim=-1)` $\rightarrow$ Original 770-dim inputs fused with 128-dim graph embeddings.
*   **Final Feature Dimension:** **898**.

### Task Heads (MLP):
1.  **Link Prediction:** 
    *   **Input:** Concatenated pair of node features ($898 \times 2 = 1796$).
    *   **Architecture:** `1796 -> 256 -> 128 -> 1`.
    *   **Loss:** `BCEWithLogitsLoss`.
2.  **Influence Regression:**
    *   **Input:** Single node feature (898-dim).
    *   **Architecture:** `898 -> 128 -> 1`.
    *   **Loss:** `MSELoss`.

---

## 3. Hybrid Retrieval & Reranking Engine (`src/api/main.py`)
### Stage 1: The Semantic Ballot
*   **Search Engine:** `pgvector` index in PostgreSQL.
*   **Query Metric:** **L2 Distance** ($< \rightarrow >$).
*   **Similarity Conversion:** `1.0 / (1.0 + L2_dist)`.

### Stage 2: The Structural Gate
*   **Alpha-Beta Fusion:** `Score = (0.9 * Semantic) + (0.1 * Structural_Boost)`.
*   **Hallucination Gate:** `threshold = 0.85`. If the paper similarity is $< 85\%$ of the top match, the **Structural Boost is zeroed out** to prevent low-relevance papers from being promoted by graph centrality.

---

## 4. The Graph-Aware RAG Pipeline (`src/api/rag_agent.py`)
*   **Model:** `gemini-1.5-flash-lite-preview`.
*   **Parameters:** `Temperature: 0.2`, `Top-p: 0.8`.
*   **Connectivity:**
    1.  **Retrieval:** Hits `/query` on the FastAPI backend.
    2.  **Augmentation:** Injects abstracts AND the GNN-predicted citation links.
    3.  **Synthesis:** Gemini uses the provided links to explain paper lineage.
*   **Security:** **System Rule #2 (No External Knowledge)** forces the model to refuse to answer if the GNN results are insufficient.

---

## 5. Storage Schema (PostgreSQL `RagDb`)
*   **Table `papers`:** `paper_id (UUID)`, `title (TEXT)`, `abstract (TEXT)`, `embedding (vector(768))`.
*   **Table `citations`:** `source_id (UUID)`, `target_id (UUID)`. Composite primary key to prevent duplicate edges.
