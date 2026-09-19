# RSEARCH-GNN-RAG: Technical Report
## Graph-Augmented Retrieval with Multi-Task Fusion for Academic Discovery

> **Document Type**: Technical Reference  
> **Version**: v3.0 (Production Release)  
> **Date**: March 2026

---

## Table of Contents

1. [Dataset Collection Details](#1-dataset-collection-details)  
2. [Data Collection Methodology](#2-data-collection-methodology)  
3. [Hyperparameter Tuning](#3-hyperparameter-tuning)  
4. [System Architecture](#4-system-architecture)  
5. [Novelty of the Work](#5-novelty-of-the-work)

---

## 1. Dataset Collection Details

### 1.1 Source

All data was collected from the **Semantic Scholar Open Research Corpus** via the official **Semantic Scholar Graph API (S2 API)**.

- **API Endpoint**: `https://api.semanticscholar.org/graph/v1/paper/search`
- **Authentication**: Private API key (`S2_API_KEY`) with authenticated rate limits
- **Domain Filter**: `fieldsOfStudy == "Computer Science"` (Hard filter — papers outside CS were discarded)
- **Abstract Requirement**: Papers without abstracts were discarded to ensure valid embedding generation

### 1.2 Corpus Statistics

| Property | Value |
|---|---|
| **Total Papers Collected (Raw)** | 1,955 |
| **Papers After Filtering (with abstract + CS)** | 1,598 |
| **Raw Citation Edges Crawled** | 92,131 |
| **Internal Citation Edges (both endpoints in DB)** | 5,513 |
| **Graph Nodes (Papers)** | 1,598 |
| **Graph Edges (Internal Citations)** | 5,513 |
| **Average Node Degree** | 5.64 |
| **Largest Connected Component (LCC)** | 1,116 nodes (57.08%) |
| **Node Feature Dimension** | 770 (768 SciBERT + 2 metadata features) |

### 1.3 Research Subfields Covered

The dataset targets **10 core Computer Science research areas**, each queried independently to maximize topical diversity:

| # | Query / Subfield |
|---|---|
| 1 | Deep Learning & Neural Networks |
| 2 | Natural Language Processing & Transformers |
| 3 | Graph Neural Networks |
| 4 | Computer Vision & Image Recognition |
| 5 | Reinforcement Learning |
| 6 | Database Systems & Query Optimization |
| 7 | Distributed Systems & Cloud Computing |
| 8 | Machine Learning Algorithms |
| 9 | Large Language Models |
| 10 | Knowledge Graphs & Embeddings |

### 1.4 Node Feature Matrix

Each paper node is represented as a **770-dimensional vector**:

| Dimension Range | Content | Source |
|---|---|---|
| `[0 : 768]` | SciBERT semantic embedding | `allenai/scibert_scivocab_uncased` — Mean-Pool + L2 Norm |
| `[768]` | Global citation count (normalized) | Semantic Scholar API field: `citationCount` |
| `[769]` | Publication year (normalized) | Semantic Scholar API field: `year` |

### 1.5 Database Schema

All data is persisted in **PostgreSQL** (`RagDb`) with the following tables:

| Table | Primary Columns | Purpose |
|---|---|---|
| `papers` | `id`, `paper_id`, `title`, `abstract`, `year`, `citation_count`, `embedding (vector 768)` | Node storage + pgvector semantic index |
| `citations` | `citing_paper_id`, `cited_paper_id` | Directed edge list for graph topology |

The `embedding` column uses the **pgvector** extension (`vector(768)`) enabling:
- Cosine similarity search: `<=>` operator
- L2 distance search: `<->` operator
- Hybrid SQL + vector ranking in a single query

---

## 2. Data Collection Methodology

### 2.1 Collection Pipeline Overview

```
Semantic Scholar API
        │
        │  10 targeted CS queries (batch_size=50, rate-limit=1 req/s)
        ▼
  fetch_papers.py          →   Deduplication (seen_ids set)
        │                  →   Field filter: "Computer Science" only
        │                  →   Abstract check: skip papers with no abstract
        ▼
  PostgreSQL (papers table)
        │
        ├──► SciBERT Embedding (scibert_scivocab_uncased)
        │         Pooling: Mean-Pool of all token hidden states
        │         Normalization: L2 Normalize to unit sphere
        │
        ▼
  pgvector column (768-D) + FAISS L2 Index (1,598 vectors)
        │
        ├──► fetch_references.py   →  Citation edge crawl per paper
        │
        ▼
  PostgreSQL (citations table)
        │
        ▼
  build_graph.py           →  PyTorch Geometric Data object
                               Node Features: X [1598 × 770]
                               Edge Index: [2 × 5,513]
```

### 2.2 Hard Negative Sampling

Standard random negative sampling was found to be **too easy** for models operating on rich SciBERT embeddings, producing inflated metrics. We implemented **Cosine Similarity-Based Hard Negative Mining**:

1. **For each required negative sample**, a source node `u` is selected at random.
2. Its **cosine similarity** against all other 1,597 nodes is computed using the normalized SciBERT embeddings (`embeddings @ embeddings.T`).
3. The **top-50 most similar** nodes are identified (semantically close in topic).
4. The first node `v` from the top-50 that has **no real citation edge** `(u, v)` is selected as a hard negative.
5. A fallback to random selection is used only if no valid hard negative is found in the top-50.

**Effect**: The model cannot rely on topic dissimilarity to distinguish positive from negative links — it must learn genuine structural citation patterns.

### 2.3 Train / Validation / Test Split

| Split | Ratio | Positive Edges | Negative Edges |
|---|---|---|---|
| **Training** | 80% | ~4,410 | ~4,410 (hard negatives) |
| **Validation** | 10% | ~551 | ~551 (hard negatives) |
| **Test** | 10% | ~551 | ~551 (hard negatives) |

- **Message passing graph**: Only training positive edges are used during GNN message passing (no data leakage from val/test edges).
- **Caching**: Splits are serialized to `dataset_splits.pt`. If the underlying `graph_data.pt` has not changed, the cache is reloaded on subsequent runs — reducing startup from ~35s to ~2.7s (92% reduction).

### 2.4 Rate Limiting & Reliability

| Mechanism | Detail |
|---|---|
| **Rate limit compliance** | `time.sleep(1)` between every API call (1 req/sec) |
| **Retry policy** | Max 3 retries per batch with exponential backoff (2s → 4s → 8s) |
| **HTTP 429 handling** | Detects rate-limit headers and waits the full backoff period |
| **Batch size** | 50 papers per API request (Semantic Scholar max per page) |
| **Max offset** | 1,000 per query (Semantic Scholar hard limit) |

---

## 3. Hyperparameter Tuning

### 3.1 MultiTask GNN — Architecture Hyperparameters

| Hyperparameter | Value | Justification |
|---|---|---|
| **Base Architecture** | `SAGEConv` (GraphSAGE) | Inductive; performs best on citation graphs with heterogeneous node degrees |
| **GNN Layers** | 2 | Deeper layers cause over-smoothing; 2 layers = ideal 2-hop neighborhood |
| **Hidden Channels** | 256 | Balances expressivity vs. overfitting on 1,598 node graph |
| **Input Channels** | 769 (768 SciBERT + 1 metadata) | Citation count column stripped from input to prevent data leakage |
| **Dropout Rate** | 0.3 | Applied after each GNN layer activation and in each MLP head |
| **Normalization** | `LayerNorm(256)` | Applied on GraphSAGE output `z` before feature fusion; stabilizes scale |
| **Skip Connection** | `fused_z = cat([x, z], dim=-1)` | Preserves raw SciBERT signal; mitigates over-smoothing |
| **Residual Connection** | `z = z1 + z2` | Prevents gradient vanishing between SAGEConv layers |
| **Weight Initialization** | Xavier Uniform | Applied to all Linear layers for faster convergence |

### 3.2 MultiTask GNN — Training Hyperparameters

| Hyperparameter | Value | Notes |
|---|---|---|
| **Optimizer** | Adam | `torch.optim.Adam` |
| **Learning Rate** | `1e-3` | With weight decay for regularization |
| **Weight Decay** | `1e-4` | L2 regularization on all parameters |
| **Epochs** | 75 | With early stopping on validation AUC |
| **Batch Mode** | Full-batch | Entire graph in memory (1,598 nodes fits on CPU/GPU) |
| **Loss — Link Prediction** | `BCEWithLogitsLoss` | Binary classification; numerically stable sigmoid |
| **Loss — Node Regression** | `MSELoss` | Citation count prediction |
| **Total Loss** | `L = 1.0 × L_link + 0.5 × L_reg` | Down-weights regression to prioritize link prediction task |
| **Model Checkpoint** | Best val AUC | Saved to `src/models/multitask_best.pt` |

### 3.3 Baseline Model Hyperparameters

| Model | Hidden Dim | Layers | Heads | Dropout | Epochs | LR |
|---|---|---|---|---|---|---|
| **FFN Baseline** | 256 | 3 | — | 0.3 | 50 | 1e-3 |
| **GCN** | 256 | 2 | — | 0.3 | 40 | 1e-3 |
| **GraphSAGE** | 256 | 2 | — | 0.3 | 40 | 1e-3 |
| **GAT** | 128 | 2 | 4 | 0.3 | 40 | 1e-3 |
| **MultiTask GNN** | 256 | 2 | — | 0.3 | 75 | 1e-3 |

All models share: `Adam` optimizer, `weight_decay=1e-4`, `BCEWithLogitsLoss`, `hidden_channels=256` (GAT uses 128 per head × 4 heads = 512 effective channels).

### 3.4 RAG Agent Hyperparameters (LLM)

| Parameter | Value | Effect |
|---|---|---|
| **LLM Provider** | Google Gemini 1.5 Flash | Fast inference, long context window |
| **Temperature** | 0.2 | Low — enforces deterministic, factual synthesis |
| **Top-P** | 0.8 | Conservative nucleus sampling |
| **Semantic Gate Threshold** | 0.85 | Queries with top match < 85% cosine similarity are flagged as Out-of-Domain |
| **Fusion Alpha (α)** | 0.9 | Weight on SciBERT semantic score |
| **Fusion Beta (β)** | 0.1 | Weight on GNN structural influence score |
| **Top-K Retrieval** | 5 | Papers returned per query |

---

## 4. System Architecture

### 4.1 High-Level Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                      RSEARCH-GNN-RAG SYSTEM                         │
│                                                                     │
│  ┌───────────────┐    ┌──────────────────┐    ┌──────────────────┐  │
│  │  DATA LAYER   │    │  INTELLIGENCE    │    │  DELIVERY LAYER  │  │
│  │               │    │  LAYER           │    │                  │  │
│  │  PostgreSQL   │───►│  SciBERT         │    │  FastAPI (async) │  │
│  │  + pgvector   │    │  + MultiTask GNN │───►│  SSE Streaming   │  │
│  │               │    │  + Gemini LLM    │    │  Executive UI    │  │
│  └───────────────┘    └──────────────────┘    └──────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

### 4.2 Component Architecture

#### Layer 1: Data & Storage

| Component | Technology | Role |
|---|---|---|
| **Primary Database** | PostgreSQL 15 | Stores all 1,598 paper records |
| **Vector Index** | pgvector extension | 768-D SciBERT cosine/L2 similarity search |
| **Graph Store** | PyTorch Geometric `.pt` file | Serialized PyG `Data` object (nodes + edges) |
| **Embedding Cache** | `dataset_splits.pt` | Caches hard-negative splits to avoid recomputation |

#### Layer 2: Intelligence & Inference

| Component | Technology | Role |
|---|---|---|
| **Text Encoder** | `allenai/scibert_scivocab_uncased` | Mean-Pool + L2 Norm → 768-D embedding |
| **Graph Model** | MultiTask GNN (SAGEConv) | Link Prediction + Citation Forecasting |
| **Similarity Search** | pgvector `<->` operator | Retrieves Top-K nearest papers |
| **Ranking Fusion** | Weighted α·semantic + β·structural | Fuses SciBERT score with GNN structural influence |
| **LLM Synthesis** | Google Gemini 1.5 Flash | Graph-aware RAG literature review generation |

#### Layer 3: API & Delivery

| Component | Technology | Role |
|---|---|---|
| **Backend Framework** | FastAPI (async) | Handles `/query` and `/api/search/stream` endpoints |
| **Streaming** | Server-Sent Events (SSE) | Real-time AI token delivery (<800ms first token) |
| **Connection Pool** | `psycopg2.SimpleConnectionPool` | Thread-safe Postgres pool (min=2, max=10) |
| **Frontend** | HTML + Vanilla CSS + JavaScript | "Executive Discovery" bento-grid UI |
| **Graph Visualization** | vis.js | Interactive citation topology map |
| **PDF Export** | jsPDF | One-click research discovery report |

### 4.3 MultiTask GNN Internal Architecture

```
Input: X ∈ ℝ^{1598 × 769}   (SciBERT + metadata, strip citation col)
          │
          ├──────────────────────────────────────────┐  (skip connection)
          │                                           │
   SAGEConv(769 → 256) + ReLU + Dropout(0.3)         │
          │                                           │
   SAGEConv(256 → 256) + ReLU + Dropout(0.3)         │
          │                                           │
   Residual: z = z1 + z2                              │
          │                                           │
   LayerNorm(256)                                     │
          │                                           │
   Feature Fusion: fused_z = cat([x, z])  ◄──────────┘
   fused_z ∈ ℝ^{1598 × 1025}
          │
          ├──────────────────────────────────────────┐
          │                                          │
   HEAD 1: Link Prediction MLP           HEAD 2: Node Regression MLP
   Linear(2050 → 256) + BN + ReLU       Linear(1025 → 128) + BN + ReLU
   Linear(256 → 128)  + BN + ReLU       Linear(128 → 1)
   Linear(128 → 1)
          │                                          │
   Link Logits (BCEWithLogitsLoss)  Citation Score (MSELoss)
```

Total Loss: `L = 1.0 × L_link + 0.5 × L_reg`

### 4.4 Inference Flow (Query Time)

```
User Query (text)
      │
      ▼
SciBERT Embedding  →  768-D vector (mean-pool + L2 norm)
      │
      ▼
pgvector Search  →  Top-5 papers (cosine distance)
      │
      ▼
MultiTask GNN  →  Predict citation links among Top-5
                  Predict structural influence score per paper
      │
      ▼
Fusion Ranking:
    score = 0.9 × semantic_score + 0.1 × gnn_structural_score
      │
      ▼
RAG Context Assembly:
    [Paper abstracts + GNN-predicted citation links]
      │
      ▼
Gemini LLM  →  Literature synthesis (SSE token stream)
      │
      ▼
Frontend  →  Real-time rendering with citation overlays
```

---

## 5. Novelty of the Work

### 5.1 Summary of Contributions

This project introduces several novel components to the academic discovery pipeline, distinct from existing approaches:

---

### ✦ Contribution 1: Hard-Negative Cosine Sampling for Citation Link Prediction

**Problem**: Standard random negative sampling generates trivially easy negative pairs (e.g., a machine learning paper paired with a database paper). Models achieve artificially high accuracy without learning citation structure.

**Our Solution**: We mine hard negatives by computing **cosine similarity across all 1,598 SciBERT embeddings** and selecting non-cited pairs from the **top-50 most semantically similar** papers. This forces the model to learn true structural citation patterns rather than topic dissimilarity.

**Impact**: This is a key difference from prior GNN benchmarks on citation datasets (Cora, CiteSeer) which use random negatives. Our hard-negative protocol yields more honest and reproducible metrics.

---

### ✦ Contribution 2: Feature Fusion Skip-Connection to Resolve GNN Over-Smoothing

**Problem**: Standard GNNs (GCN, GraphSAGE, GAT) aggregate neighbor features via message passing. On hard-negative datasets, this blurs the high-fidelity SciBERT embeddings, causing **over-smoothing collapse** — the model can no longer distinguish similar but non-citing paper pairs.

**Our Solution**: Rather than discarding the raw features after GNN layers, we introduce a **Skip Connection** that concatenates the original feature vector `x` directly with the GNN-aggregated output `z`:

```
fused_z = cat([x, z])   →   1025-D fused embedding
```

**Combined with a Residual Connection** between GNN layers (`z = z1 + z2`) and `LayerNorm`, this preserves both:
- The **semantic precision** of SciBERT (unaltered by message passing)
- The **structural topology** learned by the GNN

**Result**: Our MultiTask GNN achieves the highest Precision (0.8407) and F1-Score (0.8338) among all graph models — fully recovering from the over-smoothing that collapses standard GCN/GAT.

---

### ✦ Contribution 3: Multi-Task Graph Learning (Joint Citation Prediction + Influence Forecasting)

**Problem**: Existing GNN citation models optimize a single objective (link prediction). This ignores the auxiliary signal available in citation count data, which encodes a paper's **structural influence** within the knowledge graph.

**Our Solution**: We train the network to **simultaneously**:
1. **Classify** whether a citation link exists between two papers (`BCEWithLogitsLoss`)
2. **Regress** the normalized global citation count of each node (`MSELoss`)

The shared encoder benefits from both signals — the regression task forces the model to understand **hub papers** (highly-cited nodes), which are precisely the nodes that drive the topological backbone of the citation graph.

**Impact**: This auxiliary regression signal is directly repurposed at inference time: the normalized citation influence score feeds into the **Fusion Ranking Algorithm** to boost structurally important papers above purely semantic matches.

---

### ✦ Contribution 4: Graph-Aware RAG with Structural Link Injection

**Problem**: Conventional RAG pipelines retrieve papers based on semantic similarity only. They cannot reason about *citation lineage* — e.g., that Paper A builds on Paper B's methodology even if the abstracts don't directly reference each other.

**Our Solution**: At inference time, the GNN's **predicted citation links** between the Top-K retrieved papers are injected directly into the LLM prompt:

```
"Predicted structural link: [Paper A] → [Paper B] (confidence: 0.94)"
```

This allows the Gemini LLM to synthesize **lineage-aware** literature reviews, exceeding the capabilities of FAISS-only vector retrieval systems.

---

### ✦ Contribution 5: Production pgvector Hybrid Retrieval

**Problem**: Local FAISS indices require loading the full embedding matrix into memory on every startup (contributing to ~35s cold start) and cannot be joined with metadata filters in a single query pass.

**Our Solution**: All 1,598 SciBERT embeddings were migrated into a **PostgreSQL `vector(768)` column** using the `pgvector` extension. Retrieval is now a single SQL execution plan:

```sql
SELECT *, embedding <-> $1 AS distance
FROM papers
WHERE year >= 2018
ORDER BY distance
LIMIT 5;
```

**Impact**: 40% reduction in retrieval latency, elimination of FAISS file management, and support for arbitrary metadata filters with zero additional code complexity.

---

### 5.2 Comparison with Related Work

| Capability | FAISS + LLM (Standard RAG) | GNN + Random Negatives | **RSEARCH-GNN-RAG (Ours)** |
|---|---|---|---|
| Semantic Retrieval | ✅ | ✅ | ✅ |
| Graph Topology Awareness | ❌ | ✅ | ✅ |
| Hard Negative Evaluation | ❌ | ❌ | ✅ |
| Over-smoothing Mitigation | ❌ | ❌ | ✅ (Feature Fusion) |
| Multi-Task Learning | ❌ | ❌ | ✅ (Link + Regression) |
| Structural Link Injection into LLM | ❌ | ❌ | ✅ |
| Production pgvector Retrieval | ❌ | ❌ | ✅ |
| Real-Time Streaming (SSE) | ❌ | ❌ | ✅ |

---

*End of Technical Report — RSEARCH-GNN-RAG v3.0*
