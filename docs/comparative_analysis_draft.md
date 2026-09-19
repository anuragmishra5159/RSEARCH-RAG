# Comparative Research Analysis
**RSEARCH-GNN-RAG vs. 4 Related Papers (2024–2026)**
Authors: Anurag Mishra, Ashish Garg | March 2026

---

## Papers Compared

| # | Paper | Authors | Venue | Year |
|---|-------|---------|-------|------|
| P1 | Multimodal Fusion and Dynamic Optimization of Enterprise-Level RAG Systems | Li-Ming Huang | ResearchGate Preprint | Dec 2025 |
| P2 | CG-RAG: Research Question Answering by Citation Graph Retrieval-Augmented LLMs | Hu, Lei, Dai et al. | SIGIR 2025 | Jan 2025 |
| P3 | A Hybrid Citation Recommendation Model With SciBERT and GraphSAGE | Dinh, Pham, Nguyen, Vo et al. | IEEE TSMC | Feb 2025 |
| P4 | GNN-RAG: Graph Neural Retrieval for Large Language Model Reasoning | Mavromatis & Karypis | arXiv:2405.20139 | May 2024 |

---

## P1 — Huang 2025 (Enterprise RAG)

**What they did:** RAG pipeline for enterprise documents (text, images, tables). Dynamic chunk sizing based on query complexity. Claimed 18% improvement in answer consistency over static RAG.

**Their gaps:** No graph structure. No GNN. Tested on corporate documents only, not scientific citation networks. Preprint — not peer-reviewed.

**vs. Ours:** Different problem domain. Not a direct competitor. They go broader in modality; we go deeper in graph structure.

---

## P2 — CG-RAG, SIGIR 2025 (Hu et al.)

**What they did:** Built chunk-level citation graphs. Proposed LeSeGR — a hybrid BM25+dense+graph retrieval system. Benchmarked on PapersWithCodeQA. Accepted at SIGIR 2025.

**Their gaps:**
- No over-smoothing analysis or mitigation.
- No node-level influence regression.
- No hard-negative mining.
- No production latency profiling.
- Chunk-level graph = high memory cost at scale.

**vs. Ours:** CG-RAG is peer-reviewed and uses a public benchmark — stronger venue credibility. We cannot claim numerical superiority; different tasks and datasets. Our distinct contribution: over-smoothing fix + multi-task regression + production profiling.

---

## P3 — Dinh et al., IEEE TSMC 2025 (SciBERT + GraphSAGE)

**What they did:** Combined SciBERT embeddings with GraphSAGE for citation recommendation. Validated on FullTextPeerRead, ACL, and RefSeer benchmarks. Published in high-impact IEEE journal.

**Their gaps:**
- Same SciBERT + GraphSAGE stack as our baseline — no skip connection, no over-smoothing mitigation.
- Single-task only (recommendation). No link prediction framing. No LLM synthesis.
- Random negatives in training — methodologically easier evaluation.

**vs. Ours:** This is the closest stack to ours. Their IEEE TSMC publication independently validates SciBERT + GraphSAGE as a strong baseline. We built on top of their design and fixed the over-smoothing failure mode their setup does not address. We then extended it to multi-task learning and full RAG synthesis.

---

## P4 — GNN-RAG, arXiv 2024 (Mavromatis & Karypis)

**What they did:** Used a GNN as a dense subgraph retriever over Freebase/Wikidata knowledge graphs. GNN finds candidate answer nodes, extracts shortest paths, verbalizes them for LLM context. Benchmarked on WebQSP and CWQ. Outperformed GPT-4 on KGQA with a 7B model.

**Their gaps:**
- Node features are sparse KG entity embeddings — not dense 768-dim SciBERT vectors. Over-smoothing is not a problem in their setting.
- No multi-task head. No influence regression.
- No production latency analysis.
- Path verbalization (graph → text) is a brittle heuristic step.

**vs. Ours:** Most architecturally similar paper. Both use GNNs as structural retrievers for an LLM pipeline. Key difference: they solve general KG-QA on sparse entity graphs; we solve academic citation retrieval on dense text embeddings where over-smoothing is a real, documented problem. We cannot claim superiority — different domains, benchmarks, and tasks.

---

## Comparison Table

| Feature | P1 Huang | P2 CG-RAG | P3 Dinh et al. | P4 GNN-RAG | **Ours** |
|---|:---:|:---:|:---:|:---:|:---:|
| Publication status | Preprint | ✅ SIGIR 2025 | ✅ IEEE TSMC | ✅ arXiv (cited) | ❌ Unpublished |
| Public benchmark | ❌ | ✅ | ✅ | ✅ | ❌ Custom only |
| Graph-based retrieval | ❌ | ✅ chunk | Partial | ✅ KG paths | ✅ paper-level |
| Academic citation graph | ❌ | ✅ | ✅ | ❌ | ✅ |
| Over-smoothing analysis | ❌ | ❌ | ❌ | ❌ | ✅ |
| Textual skip connection | ❌ | ❌ | ❌ | ❌ | ✅ |
| Multi-task (link + regression) | ❌ | ❌ | ❌ | ❌ | ✅ |
| Hard-negative mining | ❌ | ❌ | ❌ | ❌ | ✅ |
| RAG + LLM synthesis | ✅ | ✅ | ❌ | ✅ | ✅ |
| Production latency profiling | Partial | ❌ | ❌ | ❌ | ✅ |
| CPU-only inference | ❌ | ❌ | ❌ | ❌ | ✅ |

---

## Where RSEARCH-GNN-RAG is Uniquely Positioned

**Across all 4 papers, no single work combines all of the following:**

1. **Over-smoothing identified and fixed.** AUC progression without skip connection: FFN 0.9488 → GCN 0.8874 → GraphSAGE 0.9074 → GAT 0.7926. With skip connection: 0.9096, best F1 0.8338 on hard-negative split.

2. **Multi-task joint learning.** Single model, two heads: link prediction (BCE) + citation influence regression (MSE). Ablation confirms neither head is redundant.

3. **Hard-negative evaluation.** Negatives defined as cosine similarity ≥ 0.85 AND zero citation links. Stricter than random negatives used in all comparison papers.

4. **End-to-end production pipeline profiled.** Cold-start: 35s → 2.7s (92% reduction). LLM first-token: 3.2s → 0.8s. CPU-only inference. Hallucination gate at 85% FAISS similarity threshold.

---

## Honest Limitations of Our Work

1. Dataset is small (1,598 nodes) and self-constructed — not reproducible by external researchers.
2. No direct numerical comparison possible with any of the 4 papers (different benchmarks, tasks, metrics).
3. The 92% latency reduction is self-relative — not measured against competitor baselines.
4. Paper is unpublished. All 4 comparison papers have passed some form of review.
5. No multimodal support (text only).
6. No multi-hop reasoning (single-hop link prediction only, unlike GNN-RAG P4).

---

*End of Comparative Analysis*
