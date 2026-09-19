# 📚 RSEARCH-GNN-RAG

> **Graph-Enhanced Scholarly Retrieval, Citation Intelligence & Retrieval-Augmented Generation**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?logo=fastapi)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 🎯 Overview

**RSEARCH-GNN-RAG** is a research-grade academic intelligence system that integrates:

| Component | Technology |
|---|---|
| 🔍 **Semantic Retrieval** | SciBERT + pgvector |
| 🕸️ **Citation Graph Modeling** | PyTorch Geometric |
| 🧠 **Multi-Task Fusion** | GraphSAGE + Skip Connections |
| 📊 **Citation Prediction & Forecasting** | Regression & Link Prediction Heads |
| ⭐ **Query-Based Ranking Fusion** | α·Semantic + β·Structural |
| 🤖 **RAG Answer Generation** | Gemini / GPT |

The system fetches Computer Science research papers from the **Semantic Scholar API**, constructs a validated citation network, learns structural representations using GNNs, enhances ranking accuracy, and generates **citation-grounded research responses**.

---

## 🧠 Problem Statement

Traditional research paper search engines rely on:
- **Keyword matching** — ignores semantic meaning
- **Raw citation count sorting** — ignores network structure and temporal dynamics

**This project proposes:** A graph-enhanced ranking system that integrates **semantic similarity**, **citation network structure**, and **temporal modeling** to dramatically improve scholarly retrieval.

---

## 🏗️ System Architecture

```
Semantic Scholar API
        │
        ▼
PostgreSQL + pgvector Storage
        │
        ▼
Citation Preprocessing & Validation
        │
        ▼
Graph Construction (PyTorch Geometric)
        │
        ▼
Feature Engineering
 ┌──────┴──────────────────────────────┐
 │  SciBERT (768-dim)  │  Global Cites  │  Year  │
 └──────┬──────────────────────────────┘
        │
        ▼
 FFN Baseline → GCN → GraphSAGE
        │
        ▼
Multi-Task Fusion GNN
 ┌───────────────────────────────┐
 │  Classification Head          │
 │  Link Prediction Head         │
 │  Citation Forecasting Head    │
 └───────────────────────────────┘
        │
        ▼
FAISS / pgvector Semantic Retrieval
        │
        ▼
Ranking Fusion: α·Semantic + β·Structural
        │
        ▼
RAG Answer Generation (Gemini / GPT)
```

---

## 📂 Project Structure

```
RSEARCH-RAG/
│
├── src/                         # 🔧 Core source code
│   ├── api/                     #    FastAPI backend & RAG agent
│   │   ├── main.py              #    Main API — /query, /api/search, /api/stream
│   │   ├── rag_agent.py         #    RAG prompt builder & streaming response
│   │   ├── fetch_papers.py      #    Semantic Scholar paper fetcher
│   │   └── fetch_references.py  #    Citation edge fetcher
│   ├── config/                  #    Settings & secrets
│   │   └── settings.py          #    DB config loader
│   ├── db/                      #    Database layer
│   │   ├── schema.sql           #    PostgreSQL schema (papers + citations tables)
│   │   ├── init_db.py           #    Initialize schema
│   │   ├── postgres.py          #    Connection pool
│   │   └── store_papers.py      #    Bulk insert helpers
│   ├── embeddings/              #    Vector embeddings & FAISS
│   │   ├── scibert_embed.py     #    Generate SciBERT embeddings
│   │   └── faiss_index.py       #    Build & query FAISS index
│   ├── graph/                   #    Citation graph
│   │   ├── build_graph.py       #    Construct PyG Data object
│   │   ├── validate_graph.py    #    Connectivity & degree validation
│   │   └── visualize_graph.py   #    Graph visualization
│   └── models/                  #    GNN model definitions & weights
│       ├── ffn.py               #    Feed-Forward Network baseline
│       ├── gcn.py               #    Graph Convolutional Network
│       ├── graphsage.py         #    GraphSAGE
│       ├── multitask_gnn.py     #    Multi-Task Fusion GNN (primary)
│       ├── dataset.py           #    Data loading & train/val/test splits
│       ├── train_gnn.py         #    GNN training loop
│       └── train_multitask.py   #    Multi-task training loop
│
├── ui/                          # 🖥️ Frontend (HTML / CSS / JS)
│   ├── index.html
│   ├── style.css
│   └── app.js
│
├── data/                        # 📦 Datasets
│   └── CORA/                    #    CORA benchmark graph dataset
│
├── benchmarks/                  # 📊 Benchmark scripts
│   ├── cora_benchmark.py
│   ├── ultimate_benchmark.py
│   └── industrial_test_suite.py
│
├── tests/                       # 🧪 Test suite
│   ├── test_end_to_end.py
│   ├── test_pgvector_api.py
│   ├── test_pipeline.py
│   └── test_rag_pipeline.py
│
├── scripts/                     # 🛠️ Utility & maintenance scripts
│   ├── check_pgvector.py        #    Verify pgvector installation
│   ├── migrate_embeddings.py    #    Migrate embeddings to pgvector
│   ├── generate_report.py       #    Generate evaluation report
│   ├── gen_figures.py           #    Regenerate all figures
│   └── make_docx.py             #    Export report to Word
│
├── plots/                       # 📈 Visualization generation scripts
│   ├── draw_arch.py
│   ├── draw_explanation.py
│   ├── plot_all_roc_curves.py
│   ├── plot_metrics_table.py
│   ├── plot_research_critical.py
│   └── plot_roc_curves.py
│
├── figures/                     # 🖼️ Generated architecture & analysis figures
├── model_roc_plots/             # 📉 Per-model ROC curve plots
├── research_plots/              # 🔬 Research evaluation plots
├── assets/                      # 🗃️ Miscellaneous project images
│
├── docs/                        # 📝 Project documentation
│   ├── ARCHITECTURE.md          #    Detailed system architecture
│   ├── SYSTEM_SPEC.md           #    System specification
│   ├── Progress.md              #    Development progress log
│   ├── technical_report.md      #    Full technical report
│   └── researchpaper.md         #    Research paper draft
│
├── results/                     # 📋 Benchmark & experiment results
│   ├── cora_results.json
│   ├── results_comparison.json
│   └── *.txt                    #    Benchmark output logs
│
├── research_paper.tex           # 📄 LaTeX source of research paper
├── requirements.txt             # 📦 Python dependencies
├── .env.example                 # 🔑 Environment variables template
├── .gitignore
├── LICENSE
└── README.md
```

---

## ⚡ Quick Start

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/anuragmishra5159/RSEARCH-RAG.git
cd RSEARCH-RAG

python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example src/config/.env
# Now edit src/config/.env with your actual credentials
```

### 3. Initialize Database

```bash
python -m src.db.init_db
```

### 4. Fetch Papers

```bash
python -m src.api.fetch_papers
python -m src.api.fetch_references
```

### 5. Generate Embeddings & Build Index

```bash
python -m src.embeddings.scibert_embed
python -m src.embeddings.faiss_index
```

### 6. Train the Multi-Task GNN

```bash
python -m src.models.train_multitask
```

### 7. Run the API Server

```bash
uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
```

Then open `http://localhost:8000` in your browser.

---

## 🔹 Pipeline Stages

| Stage | Description |
|---|---|
| **1 — Data Acquisition** | Fetch CS papers (2022–2024) from Semantic Scholar API → PostgreSQL |
| **2 — Citation Preprocessing** | Deduplicate, validate, normalize citation counts |
| **3 — Graph Construction** | Build directed citation graph as PyG `Data` object |
| **4 — Feature Engineering** | SciBERT (768-dim) + normalized citation count + year |
| **5 — GNN Training** | FFN baseline → GCN → GraphSAGE → Multi-Task Fusion GNN |
| **6 — Multi-Task Learning** | Simultaneous classification, link prediction, forecasting |
| **7 — Semantic Retrieval** | Query → SciBERT → pgvector → Top candidates |
| **8 — Ranking Fusion** | α·Semantic + β·Structural + Hard Semantic Gate |
| **9 — RAG Generation** | Top-K papers → LLM → Citation-grounded scholarly answer |

---

## 🧪 Multi-Task Fusion Architecture

To solve the **Over-Smoothing Problem** on dense text embeddings, the architecture concatenates raw SciBERT embeddings with GraphSAGE structural features via **skip connections**:

| Task | Head | Metric |
|---|---|---|
| 🏷️ Paper Classification | CS subfield softmax | Accuracy |
| 🔗 Citation Prediction | MLP on edge embeddings + negative sampling | AUC |
| 🔮 Citation Forecasting | Regression head with log transform | RMSE |

---

## 📊 Ranking Fusion Formula

$$\text{FinalScore} = \alpha \cdot \text{SemanticSimilarity} + \beta \cdot \text{StructuralBoost} \cdot \mathbb{1}[\text{gate}]$$

Where:
- **α = 0.9** — Semantic relevance weight
- **β = 0.1** — Structural (GNN) influence weight  
- **Gate** — Only papers within 15% of the top semantic match receive structural boost

---

## 🗄️ Database Schema

### `papers`
| Column | Type | Description |
|---|---|---|
| `paper_id` | TEXT PK | Semantic Scholar paper ID |
| `title` | TEXT | Paper title |
| `abstract` | TEXT | Abstract text |
| `year` | INT | Publication year |
| `citation_count` | INT | Global citation count |
| `embedding` | VECTOR(768) | pgvector SciBERT embedding |

### `citations`
| Column | Type | Description |
|---|---|---|
| `citing_paper_id` | TEXT | Source paper |
| `cited_paper_id` | TEXT | Target paper |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Data Source** | Semantic Scholar Graph API |
| **Database** | PostgreSQL + pgvector |
| **Vector Search** | FAISS + pgvector |
| **Embeddings** | SciBERT (`allenai/scibert_scivocab_uncased`) |
| **Graph Learning** | PyTorch Geometric |
| **Deep Learning** | PyTorch |
| **API Backend** | FastAPI + Uvicorn |
| **LLM** | Google Gemini / OpenAI GPT |
| **Frontend** | Vanilla HTML / CSS / JavaScript |
| **Language** | Python 3.10+ |

---

## 📈 Evaluation

| Task | Metric(s) |
|---|---|
| Ranking | Precision@10, Recall@10, nDCG@10 |
| Citation Prediction | AUC-ROC |
| Citation Forecasting | RMSE, MAE |
| Classification | Accuracy, F1 |

Full evaluation results are available in the [`results/`](results/) directory.

---

## 🔐 Security

- API keys and DB credentials stored in `src/config/.env`
- `.env` is **excluded from Git** via `.gitignore`
- Use `.env.example` as a template — **never commit real credentials**

---

## 🔬 Research Contributions

1. **Graph-enhanced scholarly ranking** using citation network topology
2. **Multi-task citation intelligence** — simultaneous classification, prediction & forecasting
3. **Temporal citation analysis** with time-decay weighting
4. **Fusion of semantic and structural signals** via gated ranking
5. **Citation-grounded RAG** for structured scholarly answer generation

---

## 👤 Author

**Anurag Mishra**  
[GitHub → github.com/anuragmishra5159](https://github.com/anuragmishra5159)

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).