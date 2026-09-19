# 📅 RSEARCH-GNN-RAG — Day-Wise Progress Log

> This file tracks the daily progress of the RSEARCH-GNN-RAG project.
> Each entry documents what was planned, what was completed, blockers encountered, and next steps.

---

## Template (copy for each new day)

```
## 📆 Day X — [DD Month YYYY]

### ✅ Completed Today
-

### 🔄 In Progress
-

### 🚧 Blockers
-

### 📌 Next Steps
-

### 🗒️ Notes
-
```

---

## 📆 Day 1 — 26 February 2026

### ✅ Completed Today
- Explored existing project structure (`src/api`, `src/db`, `src/config`)
- Reviewed all existing Python files (`fetch_papers.py`, `fetch_references.py`, `store_papers.py`, `init_db.py`, `postgres.py`, `query_papers.py`, etc.)
- Identified codebase issues (hardcoded DB credentials in `store_papers.py` and `fetch_references.py`)
- Wrote comprehensive **README.md** covering full RSEARCH-GNN-RAG system design
- Wrote **doc.md** — full 12-phase step-by-step implementation blueprint with code snippets
- Set up **Progress.md** for day-wise tracking

### 🔄 In Progress
- Phase 1: Environment & Database Setup

### 🚧 Blockers
- None yet

### 📌 Next Steps
- Update `requirements.txt` with all required packages (PyTorch, FAISS, Transformers, etc.)
- Fix hardcoded credentials in `store_papers.py` and `fetch_references.py` to use `get_connection()`
- Begin Phase 2: Data Collection (fetch 1000+ CS papers)
- Run `init_db.py` to verify DB tables are created

### 🗒️ Notes
- Project renamed from RSEARCH-RAG → **RSEARCH-GNN-RAG** to reflect the GNN + RAG scope
- Key principle: global `citation_count` must never be confused with internal graph degree

---

<!-- Add new days below this line -->

## 📆 Day 2 — 05 March 2026

### ✅ Completed Today
- **Phase 1 (Environment):** Resolved Python/Torch version conflicts (downgraded `transformers` to 4.44.2, pinned `numpy<2.0`). Successfully built Python 3.11.9 venv with full PyObject and CPU-Torch support.
- **Phase 2 (Data Collection):** Fetched 1,955 Computer Science papers from Semantic Scholar across 10 subfields. Collected 92,131 total raw citation edges.
- **Phase 3 (Graph Validation):** Built `validate_graph.py` to extract actual internal citation links.
  - Final Graph: 1,955 nodes, 5,513 internal citation edges.
  - Average Degree: 5.64.
  - Largest Connected Component (LCC): 1,116 nodes (57%).
  - Generated and saved degree distribution & layout network plots.
- **Phase 4 (Feature Engineering):**
  - Generated 768-dim abstract embeddings for all 1,955 papers using `allenai/scibert_scivocab_uncased`.
  - Built FAISS L2 index for fast semantic retrieval.
  - Created PyG `Data` object (`graph_data.pt`) with 770-dim features (SciBERT + Citation Count + Publication Year).
- **Phase 5 (FFN Baseline):** 
  - Wrote Link Prediction dataset splitter (80/10/10 Train/Val/Test + Negative Sampling).
  - Built and trained 3-layer Feed-Forward Network (`ffn.py`).
  - **Results:** Achieved **Test AUC: 0.9562**, **Test AP: 0.9488**, **Test Accuracy: 88.43%**.

### 🔄 In Progress
- Phase 6: GNN Models (GCN and GraphSAGE)

### 🚧 Blockers
- None at the moment. The graph is highly connected and features are producing great baseline results.

### 📌 Next Steps
- Implement `GCNLinkPredictor` in `src/models/gcn.py`.
- Implement `SAGELinkPredictor` in `src/models/graphsage.py`.
- Train both graph models on the exact same dataset splits to compare against the FFN Baseline.
- Move towards multi-task structure.

### 🗒️ Notes
- SciBERT embeddings are proving very powerful; the baseline FFN is already operating at ~95% AUC just on semantic content.
