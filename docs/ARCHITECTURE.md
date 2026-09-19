# System Architecture Specification: RSEARCH-GNN-RAG

This document defines the high-level architecture and data-flow directions for the **RSEARCH-GNN-RAG** hybrid scholarly intelligence system.

---

## 1. High-Level Concept
**RSEARCH-GNN-RAG** is a hybrid intelligence pipeline that fuses dense semantic retrieval (**SciBERT + FAISS**) with topological graph reasoning (**Multi-Task Fusion GNN**). Its primary goal is to surface influential research nodes that standard text-only search engines often miss due to "structural blindness."

---

## 2. Global Data-Flow Diagram

```mermaid
graph TD
    subgraph "Phase 1: Knowledge Ingestion (Offline)"
        A[Semantic Scholar API] --> B{Data Splitter}
        B -->|Abstracts| C[SciBERT Encoder]
        B -->|Metadata| D[(PostgreSQL RagDb)]
        B -->|Edges/Links| E[Adjacency Matrix COO]
        C -->|768-dim Vectors| F[(FAISS Index)]
    end

    subgraph "Phase 2: Graph Intelligence (GNN Training)"
        F --> G[Multi-Task Fusion GNN]
        E --> G
        G -->|Optimize| H[Link Prediction + Influence Regression]
    end

    subgraph "Phase 3: Hybrid Retrieval (Online)"
        I[User Query q] --> J[SciBERT Encoder]
        J --> K[FAISS Similarity Search]
        K -->|Top-100| L[Semantic Gating Filter]
        L -->|Passed Candidates| M[GNN High-Resolution Reranker]
        M -->|alpha-beta Fusion| N[Top-K Citations]
    end

    subgraph "Phase 4: Synthesis & Response"
        N --> O[RAG Prompt Constructor]
        O --> P[Large Language Model]
        P -->|SSE Stream| Q[User UI Dashboard]
    end
```

---

## 3. Directional Flow Explanations

### Flow 1: The "Harvest" (Vertical Downward)
*   **Source:** External API (Semantic Scholar).
*   **Direction:** Ingestion $\rightarrow$ Vectorization $\rightarrow$ Persistence.
*   **Logic:** This flow is strictly one-way. Raw JSON is enriched into **SciBERT embeddings** and **COO Sparse Edge Indices**. By the end of this flow, the "World of Papers" has been successfully projected into a local vector-graph space.

### Flow 2: The "Structural Brain" (Circular/Internal)
*   **Source:** Local Adjacency (PostgreSQL) + FAISS Vectors.
*   **Direction:** Training $\rightarrow$ Optimisation $\rightarrow$ Weights.
*   **Logic:** This is a **Skip-Fusion** process. The GNN uses **SAGEConv** (Message Passing) to understand neighborhood context, but the **Skip Connection** ensures that the raw textual variance from SciBERT is preserved. It solves two tasks at once: finding missing links and forecasting paper influence.

### Flow 3: The "Discovery Engine" (Horizontal / Linear)
*   **Source:** Live User Query.
*   **Direction:** Query $\rightarrow$ Retrieval $\rightarrow$ Reranking $\rightarrow$ LLM.
*   **Terminal Logic:** 
    1.  **FAISS** (Speed): Finds the semantic ballpark.
    2.  **Semantic Gating** (Defense): Drops the result if the similarity is $< 85\%$.
    3.  **GNN Reranking** (Depth): Injects structural authority into the ranking.
    4.  **$\alpha$-$\beta$ Fusion:** Balances content vs. structure ($0.9$ vs. $0.1$).

---

## 4. Key Terminology & Components

### 4.1 Multi-Task Fusion GNN
The core architectural innovation. It uses a **Two-Layer GraphSAGE backbone** with a concatenative feature bypass (**Skip Connection**). 
*   **Head 1 (Link Prediction):** Predicts citations based on structural similarity.
*   **Head 2 (Regression):** Predicts citation counts (influence) to surface "Hub" papers.

### 4.2 Semantic Gating
A critical security layer. It prevents **RAG Hallucinations** by ensuring that the search results provided to the LLM are factually similar to the user's query context.

### 4.3 SSE (Server-Sent Events)
The communication protocol used for the UI. It enables real-time "streaming" of the academic synthesis, ensuring low perceived latency for the user.

---

## 5. Technology Stack Summary
*   **Database:** PostgreSQL + pgvector (Structural & Meta Storage)
*   **Indexing:** FAISS (Sub-ms Semantic Retrieval)
*   **GNN Framework:** PyTorch Geometric (Topological Reasoning)
*   **Language Model Interface:** Google Gemini (Generative Synthesis)
*   **Vectorization:** SciBERT (HuggingFace Transformers)
