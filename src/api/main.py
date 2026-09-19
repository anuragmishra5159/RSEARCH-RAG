"""
RSEARCH-GNN-RAG: FastAPI Backend
Exposes a /query endpoint that runs the entire SciBERT -> FAISS -> GNN pipeline
and returns the structured context for the LLM.
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import numpy as np
import faiss
import os
import json
from transformers import AutoTokenizer, AutoModel

from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
import google.generativeai as genai
from pgvector.psycopg2 import register_vector
from src.api.rag_agent import format_prompt

from src.db.postgres import get_connection
from src.models.multitask_gnn import MultiTaskGNN
from src.models.dataset import load_and_split_data

# Init LLM Config for API calls
load_dotenv('src/config/.env')
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
llm_model = genai.GenerativeModel('models/gemini-3.1-flash-lite-preview')

app = FastAPI(title="RSEARCH-GNN API", description="Semantic Search & GNN Ranking", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Global State Loaded Once at Startup ---
STATE = {}

@app.on_event("startup")
def load_all_models():
    print("Initializing Backend Models...")
    DATA_DIR = "src/embeddings/data"
    FAISS_INDEX_PATH = os.path.join(DATA_DIR, "faiss_index.bin")
    MAPPING_PATH = os.path.join(DATA_DIR, "paper_ids.npy")
    GNN_MODEL_PATH = "src/models/multitask_best.pt"

    # Load Mapping
    STATE["mapping"] = np.load(MAPPING_PATH, allow_pickle=True).tolist()
    STATE["pid_to_idx"] = {pid: i for i, pid in enumerate(STATE["mapping"])}
    STATE["idx_to_pid"] = {i: pid for i, pid in enumerate(STATE["mapping"])}
    
    # pgvector: Check connection and register type
    print("Registering pgvector in PostgreSQL...")
    from src.db.postgres import get_connection, release_connection
    conn = get_connection()
    try:
        register_vector(conn)
    finally:
        release_connection(conn)
    
    # Load SciBERT (Offline Mode - bypassing HuggingFace DNS network checks)
    STATE["tokenizer"] = AutoTokenizer.from_pretrained("allenai/scibert_scivocab_uncased", local_files_only=True)
    STATE["scibert"] = AutoModel.from_pretrained("allenai/scibert_scivocab_uncased", local_files_only=True)
    STATE["scibert"].eval()

    # Load GNN
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    STATE["device"] = device
    
    data = load_and_split_data() # Requires GRAPH_PATH
    full_x = data['x'].to(device)
    x_input = torch.cat([full_x[:, :768], full_x[:, 769:]], dim=1)
    
    gnn = MultiTaskGNN(in_channels=x_input.size(1), hidden_channels=256).to(device)
    gnn.load_state_dict(torch.load(GNN_MODEL_PATH, map_location=device))
    gnn.eval()
    
    STATE["gnn"] = gnn
    STATE["x_input"] = x_input
    STATE["train_edges"] = data['train_pos'].to(device)
    print("Initialization Complete.")


# --- Request and Response Models ---
class QueryRequest(BaseModel):
    query: str
    top_k: int = 5

class PaperNode(BaseModel):
    paper_id: str
    title: str
    year: int
    actual_citations: int
    fusion_score: float
    semantic_score: float
    gnn_boost: float
    abstract: str

class CitationLink(BaseModel):
    source_title: str
    target_title: str
    confidence: float

class QueryResponse(BaseModel):
    query: str
    retrieved_papers: list[PaperNode]
    predicted_links: list[CitationLink]


# --- Helper Functions ---
def embed_text(text: str):
    """Generate Mean-Pooled + L2 Normalized embeddings for queries."""
    tokens = STATE["tokenizer"](text, padding=True, truncation=True, max_length=512, return_tensors="pt").to(STATE["device"])
    with torch.no_grad():
        output = STATE["scibert"](**tokens)
    
    # Mean Pooling: Average all token embeddings
    attention_mask = tokens['attention_mask']
    last_hidden_state = output.last_hidden_state
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    sum_embeddings = torch.sum(last_hidden_state * mask, 1)
    sum_mask = torch.clamp(mask.sum(1), min=1e-9)
    mean_embeddings = sum_embeddings / sum_mask
    
    # L2 Normalization for Cosine Similarity search
    norm_embeddings = torch.nn.functional.normalize(mean_embeddings, p=2, dim=1)
    return norm_embeddings.cpu().numpy()

def fetch_semantic_papers(query_vector: np.ndarray, top_k: int):
    """Retrieves top-K papers using pgvector L2 distance."""
    from src.db.postgres import get_connection, release_connection
    conn = get_connection()
    try:
        register_vector(conn)
        cur = conn.cursor()
        # <-> is L2 distance, <=> is cosine distance, <#> is negative inner product
        query = """
            SELECT paper_id, title, year, citation_count, abstract, (embedding <-> %s) as distance 
            FROM papers 
            ORDER BY distance 
            LIMIT %s
        """
        cur.execute(query, (query_vector[0], top_k))
        results = cur.fetchall()
        
        metadata = {}
        retrieved_pids = []
        distances = []
        
        for row in results:
            pid = row[0]
            retrieved_pids.append(pid)
            metadata[pid] = {
                "title": row[1],
                "year": row[2],
                "citations": row[3],
                "abstract": row[4]
            }
            distances.append(float(row[5]))
            
        return retrieved_pids, distances, metadata
    finally:
        release_connection(conn)


# --- Main Endpoint ---
@app.post("/query", response_model=QueryResponse)
async def run_gnn_query(req: QueryRequest):
    try:
        from fastapi.concurrency import run_in_threadpool
        # 1. Embed Query
        query_emb = await run_in_threadpool(embed_text, req.query)
        
        # 2. pgvector Search (Hybrid Metadata + Vector)
        retrieved_pids, dists_list, metadata = await run_in_threadpool(fetch_semantic_papers, query_emb, req.top_k)
        
        retrieved_pyg_indices = []
        for pid in retrieved_pids:
            if pid in STATE["pid_to_idx"]:
                retrieved_pyg_indices.append(STATE["pid_to_idx"][pid])
            else:
                # Should not happen if DB and graph are synced, but good for safety
                print(f"⚠️ Warning: Paper {pid} found in DB but not in PyG Graph.")
        
        # 3. GNN Inference
        with torch.no_grad():
            fused_embeddings = STATE["gnn"].encode(STATE["x_input"], STATE["train_edges"])
            
            # Regression Scores
            all_reg_preds = STATE["gnn"].node_reg_head(fused_embeddings).squeeze(-1)
            
            # Link Prediction (pairs)
            pairs = []
            for i in range(len(retrieved_pyg_indices)):
                for j in range(len(retrieved_pyg_indices)):
                    if i != j:
                        pairs.append((retrieved_pyg_indices[i], retrieved_pyg_indices[j]))
                        
            predicted_links = []
            if pairs:
                pred_edges = torch.tensor(pairs, dtype=torch.long).t().to(STATE["device"])
                src_feats = fused_embeddings[pred_edges[0]]
                dst_feats = fused_embeddings[pred_edges[1]]
                edge_feats = torch.cat([src_feats, dst_feats], dim=-1)
                
                logits = STATE["gnn"].link_pred_head(edge_feats).squeeze(-1)
                probs = torch.sigmoid(logits).cpu().numpy()
                
                for p_idx, (src_idx, dst_idx) in enumerate(pairs):
                    prob = probs[p_idx]
                    if prob > 0.8: # Threshold
                        src_title = metadata[STATE["idx_to_pid"][src_idx]]["title"]
                        dst_title = metadata[STATE["idx_to_pid"][dst_idx]]["title"]
                        predicted_links.append(CitationLink(source_title=src_title, target_title=dst_title, confidence=float(prob)))

        # 4. Construct Response
        response_papers = []
        # Convert L2 distance to pure similarity (0 to 1)
        raw_semantic_scores = [1.0 / (1.0 + float(dist)) for dist in dists_list]
        
        # Min-Max Normalize ONLY the GNN influence to keep it bounded 0 to 1
        raw_gnn_scores = [float(all_reg_preds[py_idx].item()) for py_idx in retrieved_pyg_indices]
        def min_max_scale(vals):
            if not vals: return []
            min_v, max_v = min(vals), max(vals)
            if max_v - min_v < 1e-6: return [0.5] * len(vals)
            return [(v - min_v) / (max_v - min_v) for v in vals]
            
        norm_semantic = raw_semantic_scores # Use absolute similarity
        norm_gnn = min_max_scale(raw_gnn_scores)
        
        print("\n--- FUSION DEBUG ---")
        for i, pid in enumerate(retrieved_pids):
            print(f"[{metadata[pid]['title'][:20]}] SemRAW: {raw_semantic_scores[i]:.4f} -> {norm_semantic[i]:.4f} | GnnRAW: {raw_gnn_scores[i]:.4f} -> {norm_gnn[i]:.4f}")
        print("--------------------\n")
        
        # Alpha/Beta Fusion Weights
        ALPHA = 0.9  # 90% weight on Textual Semantic Relevance
        BETA = 0.1   # 10% weight on Structural Network Influence
        
        # Hard Gating: Find max semantic relevance to set threshold
        max_sem = max(norm_semantic) if norm_semantic else 1.0
        
        for i, (pid, py_idx) in enumerate(zip(retrieved_pids, retrieved_pyg_indices)):
            meta = metadata[pid]
            # Semantic Gate: Papers must be within 15% of the top semantic match to receive structural boost
            gate = 1.0 if (norm_semantic[i] >= 0.85 * max_sem) else 0.0
            structural_boost = norm_gnn[i] * gate
            
            fusion_score = (ALPHA * norm_semantic[i]) + (BETA * structural_boost)
            
            if gate == 0:
                print(f"🚫 Gated Structural Boost for: {meta['title'][:30]}... (Sem: {norm_semantic[i]:.3f} vs Max: {max_sem:.3f})")
            
            response_papers.append(
                PaperNode(
                    paper_id=pid,
                    title=meta["title"],
                    year=meta["year"],
                    actual_citations=meta["citations"],
                    fusion_score=fusion_score,
                    semantic_score=norm_semantic[i],
                    gnn_boost=structural_boost,
                    abstract=meta["abstract"]
                )
            )
            
        # Sort papers by final fusion score (highest first)
        response_papers.sort(key=lambda x: x.fusion_score, reverse=True)

        return QueryResponse(
            query=req.query,
            retrieved_papers=response_papers,
            predicted_links=predicted_links
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/suggestions")
async def get_random_suggestions():
    """Fetches 4 random paper titles from the database to use as UI search suggestions."""
    from src.db.postgres import get_connection, release_connection
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("SELECT title FROM papers ORDER BY RANDOM() LIMIT 6")
        results = cur.fetchall()
        return {"suggestions": [row[0] for row in results]}
    finally:
        release_connection(conn)


class SearchResponse(BaseModel):
    graph_data: QueryResponse
    ai_summary: str

@app.post("/api/search", response_model=SearchResponse)
async def run_full_search(req: QueryRequest):
    """Hits the local graph query, generates AI summary, and returns the full package to the UI."""
    graph_data_obj = await run_gnn_query(req)
    # Convert to dict for the old format_prompt
    graph_data_dict = graph_data_obj.dict()
    
    if not graph_data_dict["retrieved_papers"]:
        return SearchResponse(graph_data=graph_data_obj, ai_summary="Based on the provided literature, I cannot answer this query.")
        
    prompt = format_prompt(graph_data_dict)
    
    try:
        # Use precision-calibrated generation for the UI as well
        response = llm_model.generate_content(
            prompt,
            generation_config={
                "temperature": 0.2,
                "top_p": 0.8,
                "max_output_tokens": 1024
            }
        )
        ai_summary = response.text
    except Exception as e:
        print(f"LLM Error: {e}")
        ai_summary = "An error occurred while generating the AI summary. Please check your API limits."
        
    return SearchResponse(graph_data=graph_data_obj, ai_summary=ai_summary)

from fastapi.responses import StreamingResponse
from src.api.rag_agent import generate_streaming_rag_response

@app.get("/api/search/stream")
async def run_streaming_search(query: str):
    """SSE endpoint for real-time AI summary generation."""
    from fastapi.concurrency import run_in_threadpool
    import anyio

    async def event_generator():
        try:
            # generate_streaming_rag_response is a synchronous generator.
            # We must run the iteration in a way that doesn't block the async loop.
            def get_chunks():
                return list(generate_streaming_rag_response(query))

            # Strategy: Run the generator in a thread and yield chunks
            # A more advanced way would be a queue-based async generator,
            # but for this scale, list-wrapping or simple thread-iteration works.
            # Let's use a simple thread-safe queue approach for true streaming.
            from queue import Queue
            from threading import Thread

            q = Queue()
            def producer():
                for chunk in generate_streaming_rag_response(query):
                    q.put(chunk)
                q.put(None) # Sentinel

            Thread(target=producer).start()

            while True:
                # Use anyio to non-blocking-ly wait for queue items
                chunk = await anyio.to_thread.run_sync(q.get)
                if chunk is None:
                    break
                # Encode chunk as JSON to safely escape newlines for SSE
                yield f"data: {json.dumps(chunk)}\n\n"
            
            yield f"data: {json.dumps('[DONE]')}\n\n"
        except Exception as e:
            yield f"data: {json.dumps(f'Error: {str(e)}')}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

# Mount the static UI directory at the root
app.mount("/", StaticFiles(directory="ui", html=True), name="ui")
