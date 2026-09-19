# 📘 PROJECT EXECUTION DOCUMENT

## RSEARCH-GNN-RAG — Step-by-Step Implementation Blueprint

---

## 🎯 Project Objective

Build a **Graph-Enhanced Scholarly Retrieval System** that:

1. Collects Computer Science research papers from Semantic Scholar
2. Constructs a validated citation graph
3. Trains a novel **Multi-Task Fusion Architecture** to solve GNN text over-smoothing
4. Improves query-based ranking with Alpha/Beta fusion scoring
5. Integrates Retrieval-Augmented Generation (RAG) for answer synthesis

---

## 🧭 Phase-Wise Execution Plan

---

## 🔹 Phase 1 — Project Setup & Environment

### Step 1.1 — Create Virtual Environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate
```

### Step 1.2 — Install Dependencies

```bash
pip install requests psycopg2-binary python-dotenv torch torch-geometric \
            transformers faiss-cpu scikit-learn matplotlib pandas numpy
```

Or add all to `requirements.txt` and run:

```bash
pip install -r requirements.txt
```

### Step 1.3 — Configure Environment Variables

Create `src/config/.env`:

```env
S2_API_KEY=your_semantic_scholar_api_key

DB_NAME=RagDb
DB_USER=postgres
DB_PASSWORD=your_postgres_password
DB_HOST=localhost
DB_PORT=5432
```

> ⚠️ Never commit `.env` to Git. It is already listed in `.gitignore`.

### Step 1.4 — Database Setup

In `psql` or pgAdmin:

```sql
CREATE DATABASE "RagDb";
```

Initialize tables:

```bash
python -m src.db.init_db
```

### Step 1.5 — Verify Setup

```bash
python -m src.test_setup
python -m src.db.test_db
```

**Deliverables:**
- ✅ Virtual environment active
- ✅ All packages installed
- ✅ Database connection working
- ✅ `papers` and `citations` tables initialized

---

## 🔹 Phase 2 — Data Collection

### Step 2.1 — Fetch Papers from Semantic Scholar

**Constraints:**

| Property | Value |
|---|---|
| Domain | Computer Science |
| Time Range | Last 2–3 years |
| Target Size | 1,000–1,500 papers |

**Fields to extract:**
- `paper_id`, `title`, `abstract`, `year`
- `citationCount`, `referenceCount`, `references`

Run:

```bash
python -m src.db.store_papers
```

### Step 2.2 — Fetch Citation Edges

```bash
python -m src.api.fetch_references
```

This populates the `citations` table with directed citation edges between stored papers.

### Step 2.3 — Verify Data

```bash
python -m src.query_papers
```

**Deliverables:**
- ✅ 1,000+ papers stored with metadata
- ✅ Citation edges stored in `citations` table
- ✅ Data validated in PostgreSQL

---

## 🔹 Phase 3 — Citation Preprocessing & Validation

> This is the most critical research step. A poorly constructed graph will invalidate all downstream model results.

### Step 3.1 — Data Cleaning

- [ ] Remove duplicate `paper_id` entries
- [ ] Remove papers with `NULL` or empty abstracts
- [ ] Verify `fieldsOfStudy` = "Computer Science"
- [ ] Confirm `citationCount` stored correctly (global value from API)

### Step 3.2 — Citation Edge Filtering

- Keep only **internal edges** (both `citing_paper_id` AND `cited_paper_id` must exist in `papers` table)
- Remove all edges pointing to papers outside the dataset

```sql
DELETE FROM citations
WHERE cited_paper_id NOT IN (SELECT paper_id FROM papers);
```

### Step 3.3 — Graph Validation

Compute the following metrics before proceeding to model training:

| Metric | Minimum Requirement |
|---|---|
| Average node degree | ≥ 3 |
| Largest connected component | ≥ 60% of total nodes |
| Papers with missing abstracts | 0 |

> If minimum criteria are not met → increase dataset size and re-fetch.

### Step 3.4 — Citation Metric Separation

Maintain strict separation:

| Metric | Source | Usage |
|---|---|---|
| `citation_count` (global) | Semantic Scholar API | Feature input |
| Internal in-degree | Computed from `citations` table | Graph statistics |
| Internal out-degree | Computed from `citations` table | Graph statistics |

> ⚠️ Never substitute or mix global citation count with internal graph degree.

**Deliverables:**
- ✅ Clean, validated citation graph
- ✅ Graph statistics documented
- ✅ Degree distribution confirmed

---

## 🔹 Phase 4 — Feature Engineering

### Step 4.1 — Generate SciBERT Embeddings

For each paper abstract:

```python
from transformers import AutoTokenizer, AutoModel
import torch

tokenizer = AutoTokenizer.from_pretrained("allenai/scibert_scivocab_uncased")
model = AutoModel.from_pretrained("allenai/scibert_scivocab_uncased")

def get_embedding(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    return outputs.last_hidden_state[:, 0, :].squeeze().numpy()  # CLS token
```

- Output: `768`-dimensional float vector per paper
- Save embedding matrix to disk (`embeddings.npy`)

### Step 4.2 — Normalize Citation Count

Choose **one** normalization strategy:

```python
import numpy as np

# Option A: Log normalization (preferred for skewed distributions)
normalized_citation = np.log1p(citation_count)

# Option B: Age-adjusted normalization
current_year = 2026
normalized_citation = citation_count / (current_year - year + 1)
```

### Step 4.3 — Normalize Publication Year

```python
normalized_year = (year - min_year) / (max_year - min_year)
```

### Step 4.4 — Construct Node Feature Matrix

```python
import numpy as np

# Shape: (N, 770)  →  768 SciBERT + 1 citation + 1 year
X = np.concatenate([
    scibert_embeddings,                      # (N, 768)
    normalized_citations.reshape(-1, 1),     # (N, 1)
    normalized_years.reshape(-1, 1)          # (N, 1)
], axis=1)
```

### Step 4.5 — Build PyTorch Geometric Graph

```python
import torch
from torch_geometric.data import Data

x = torch.tensor(X, dtype=torch.float)
edge_index = torch.tensor(edge_array, dtype=torch.long).t().contiguous()  # (2, E)

graph_data = Data(x=x, edge_index=edge_index)
```

**Deliverables:**
- ✅ SciBERT embeddings generated for all papers
- ✅ Feature matrix `X ∈ ℝ^(N×770)` constructed
- ✅ `edge_index` tensor built from `citations` table

---

## 🔹 Phase 5 — Baseline Model (FFN)

**Purpose:** Establish a semantic-only performance baseline — no graph structure used.

### Architecture

```python
import torch.nn as nn

class FFNBaseline(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, output_dim)
        )
    def forward(self, x):
        return self.net(x)
```

### Training & Evaluation

- Task: Paper classification (CS subfield prediction)
- Metrics: `Precision@10`, `nDCG@10`
- Record all metrics for later comparison

**Deliverables:**
- ✅ Baseline accuracy recorded
- ✅ Ranking performance (Precision@10, nDCG@10) documented

---

## 🔹 Phase 6 — Graph Neural Network Models

### Step 6.1 — Graph Convolutional Network (GCN)

```python
from torch_geometric.nn import GCNConv
import torch.nn.functional as F

class GCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.3, training=self.training)
        return self.conv2(x, edge_index)
```

**Evaluate vs. FFN baseline:**
- Ranking improvement (nDCG@10)
- AUC for citation link prediction

---

### Step 6.2 — GraphSAGE *(Primary Backbone)*

```python
from torch_geometric.nn import SAGEConv

class GraphSAGE(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.3, training=self.training)
        return self.conv2(x, edge_index)
```

Compare results against GCN. GraphSAGE becomes the **primary backbone**.

---

### Step 6.3 — Spatio-Temporal Enhancement

Add temporal features to GraphSAGE:

```python
# Time-decay edge weight
time_diff = current_year - paper_year
time_weight = np.exp(-0.1 * time_diff)

# Append to feature matrix
X_temporal = np.concatenate([X, time_weight.reshape(-1, 1)], axis=1)
```

Compare against previous models.

**Deliverables:**
- ✅ Model comparison table (FFN → GCN → GraphSAGE → Temporal)
- ✅ Best model identified

---

## 🔹 Phase 7 — Multi-Task Fusion Architecture

Train the shared GraphSAGE backbone with multiple output heads simultaneously, utilizing **Textual Skip Connections** to fuse the raw 768-dim SciBERT vectors directly into the classification layer to prevent topological over-smoothing.

### Simultaneous Task Heads

| Task | Head Type | Loss | Metric |
|---|---|---|---|
| Paper Classification | Linear + Softmax | CrossEntropy | Accuracy |
| Citation Prediction | MLP on edge embeddings | BCELoss | AUC |
| Future Citation Forecasting | Regression head | MSELoss (log scale) | RMSE, MAE |

### Training Strategy

```python
total_loss = loss_classification + lambda1 * loss_link_pred + lambda2 * loss_forecast
```

Tune `lambda1`, `lambda2` via validation performance.

**Deliverables:**
- ✅ AUC (citation prediction) recorded
- ✅ Accuracy (classification) recorded
- ✅ RMSE / MAE (forecasting) recorded

---

## 🔹 Phase 8 — FAISS Semantic Retrieval

### Step 8.1 — Build FAISS Index

```python
import faiss
import numpy as np

dimension = 768
index = faiss.IndexFlatL2(dimension)
index.add(np.array(scibert_embeddings, dtype='float32'))

faiss.write_index(index, "faiss_index.bin")
```

### Step 8.2 — Query Retrieval

```python
index = faiss.read_index("faiss_index.bin")

query_embedding = get_embedding(user_query).reshape(1, -1).astype('float32')
distances, indices = index.search(query_embedding, k=100)

top_100_paper_ids = [paper_ids[i] for i in indices[0]]
```

**Deliverables:**
- ✅ FAISS index built and saved
- ✅ Top-100 semantic retrieval working correctly

---

## 🔹 Phase 9 — Ranking Fusion

Combine semantic and graph-based signals into a unified ranking score.

### Fusion Formula

$$\text{FinalScore} = \alpha \cdot \text{SemanticSimilarity} + \beta \cdot \text{GNNScore} + \gamma \cdot \text{TemporalWeight}$$

```python
def compute_final_score(semantic_sim, gnn_score, temporal_weight,
                         alpha=0.4, beta=0.4, gamma=0.2):
    return alpha * semantic_sim + beta * gnn_score + gamma * temporal_weight
```

Tune `α`, `β`, `γ` on a validation set.

### Evaluate

| Metric | Target |
|---|---|
| Precision@10 | Higher than FFN baseline |
| nDCG@10 | Higher than FFN baseline |

**Deliverables:**
- ✅ Ranking score computed for all retrieved papers
- ✅ Top-K re-ranked papers confirmed
- ✅ Improvement over baseline documented

---

## 🔹 Phase 10 — RAG Integration

### Step 10.1 — Build Context from Top Papers

```python
def build_context(top_papers):
    context = ""
    for i, paper in enumerate(top_papers[:10], 1):
        context += f"[{i}] Title: {paper['title']}\nAbstract: {paper['abstract']}\n\n"
    return context
```

### Step 10.2 — Query LLM

```python
import openai  # or google.generativeai for Gemini

def generate_answer(user_query, context):
    prompt = f"""You are a research assistant. Using the following papers as context,
answer the query in a structured and citation-grounded manner.

Query: {user_query}

Papers:
{context}

Answer:"""
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content
```

**Deliverables:**
- ✅ End-to-end query pipeline working
- ✅ LLM responses grounded in retrieved paper content

---

## 🔹 Phase 11 — Evaluation & Reporting

Compile the following artifacts:

| Report | Content |
|---|---|
| Graph Statistics Report | Nodes, edges, degree, connectivity |
| Model Comparison Table | FFN / GCN / GraphSAGE / Temporal — all metrics |
| Ranking Improvement Chart | nDCG@10, Precision@10 across models |
| Citation Prediction Metrics | AUC per model |
| Forecasting Metrics | RMSE, MAE |
| Degree Distribution Plot | Histogram of in/out degree |
| Training Loss Curves | Loss vs. epoch for each model |

---

## 🔹 Phase 12 — Final Validation Checklist

Before project submission:

- [ ] Dataset size ≥ 1,000 papers
- [ ] Average graph degree ≥ 3
- [ ] Largest connected component ≥ 60% of nodes
- [ ] No papers with missing abstracts
- [ ] Global citation count ≠ internal graph degree (separated correctly)
- [ ] All models compared against FFN baseline
- [ ] Ranking improved over baseline (nDCG@10)
- [ ] Evaluation metrics fully documented
- [ ] RAG system generating grounded, citation-referenced responses
- [ ] `.env` not committed to Git

---

## 🧠 Key Research Principles

1. **Never mix** global citation count with internal graph degree
2. **Always validate** the graph before training any GNN
3. **Compare every model** against the FFN baseline
4. **Keep ranking** as the primary evaluation objective
5. **Incremental complexity** — don't skip directly to multi-task learning
6. **Document all results** — even negative results are informative

---

## 📌 Implementation Order Summary

```
Phase 1: Setup & Environment
    ↓
Phase 2: Data Collection (1000+ papers + citations)
    ↓
Phase 3: Preprocessing & Graph Validation
    ↓
Phase 4: Feature Engineering (SciBERT + normalization)
    ↓
Phase 5: FFN Baseline (semantic-only)
    ↓
Phase 6: GCN → GraphSAGE → Spatio-Temporal GNN
    ↓
Phase 7: Multi-Task Learning (optional heads)
    ↓
Phase 8: FAISS Semantic Retrieval
    ↓
Phase 9: Ranking Fusion
    ↓
Phase 10: RAG Integration
    ↓
Phase 11: Evaluation & Reporting
    ↓
Phase 12: Final Validation Checklist
```

---

## 🏁 Final Deliverables

| Deliverable | Description |
|---|---|
| 🗄️ Clean citation graph | Validated, filtered, graph-ready |
| 📊 GNN comparison results | FFN vs. GCN vs. GraphSAGE vs. Temporal |
| ⭐ Ranking improvement proof | nDCG@10, Precision@10 |
| 🔗 Multi-task learning results | AUC, Accuracy, RMSE |
| 🤖 Working RAG system | End-to-end query → answer pipeline |
| 📝 Research-grade documentation | README.md + doc.md |

---

*Document maintained by: **Anurag Mishra***  
*GitHub: [github.com/anuragmishra5159](https://github.com/anuragmishra5159)*
