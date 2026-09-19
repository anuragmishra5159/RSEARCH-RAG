
"""
RSEARCH-GNN-RAG: LLM Integration Agent
This script queries the local FastAPI endpoint for structured graph data
and passes it to Google Gemini to generate a high-quality literature review.
"""
import requests
import json
import os
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables
load_dotenv('src/config/.env')

# Configure Gemini
try:
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    if not GEMINI_API_KEY:
        print("⚠️ Warning: GEMINI_API_KEY not found in src/config/.env")
        model = None
    else:
        genai.configure(api_key=GEMINI_API_KEY)
        model = genai.GenerativeModel('models/gemini-3.1-flash-lite-preview')
except Exception as e:
    print(f"⚠️ Warning: Gemini failed to initialize: {e}")
    model = None

# API Config
API_URL = "http://127.0.0.1:8000/query"

def get_graph_context(query: str, top_k: int = 5):
    """Hits the local FastAPI endpoint to get FAISS+GNN sorted papers and links."""
    print(f"\n🔍 Querying Graph Backend for: '{query}'...")
    try:
        response = requests.post(API_URL, json={'query': query, 'top_k': top_k})
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"❌ Failed to reach backend API. Is uvicorn running? Error: {e}")
        return None

def format_prompt(graph_data: dict) -> str:
    """Converts the JSON backend response into a structured Graph-Aware LLM prompt."""
    query = graph_data["query"]
    papers = graph_data["retrieved_papers"]
    links = graph_data.get("predicted_links", [])

    prompt = f"""--- SYSTEM ROLE ---
You are a strictly fact-based academic research assistant.

You must follow these rules with ZERO exceptions:

1. USE ONLY THE PROVIDED INFORMATION  
   You must only use the information from the sections "RETRIEVED PAPERS" and "PREDICTED CITATION RELATIONSHIPS".

2. NO EXTERNAL KNOWLEDGE  
   Do not use prior knowledge, assumptions, or general knowledge outside the provided context.

3. VERIFIABLE CLAIMS ONLY  
   Every statement must include an inline citation referencing the paper number. Example: [1], [2].

4. STRUCTURAL REASONING  
   Use the "PREDICTED CITATION RELATIONSHIPS" to explain the lineage and connections between papers. You should explicitly mention if a paper builds upon or cites another based on these structural links to provide a more holistic answer.

5. NO FABRICATION  
   Do not invent details not present in the abstracts, but you SHOULD use the structural links to explain model relationships.

6. MANDATORY REFUSAL  
   If the retrieved abstracts DO NOT contain enough information to answer the query, you MUST respond EXACTLY with this sentence and nothing else:
   "Based on the provided literature, I cannot answer this query."
   DO NOT add references. DO NOT summarize the unrelated papers. STOP generating immediately after this sentence.

7. AUTOMATIC BIBLIOGRAPHY  
   If you DO answer the query, you must include a section titled "References" at the end, listing all cited papers with their number and title.

--- RETRIEVED PAPERS ---
"""
    # Add Paper Context with metadata
    for i, p in enumerate(papers):
        prompt += f"[{i+1}] Title: {p['title']}\n"
        prompt += f"    Year: {p.get('year', 'Unknown')}\n"
        prompt += f"    Abstract: {p['abstract']}\n\n"

    # Add Graph Structure
    prompt += "--- PREDICTED CITATION RELATIONSHIPS ---\n"
    if links:
        # Create a mapping of Title -> Index for easier prompt reading
        title_to_idx = {p['title']: i+1 for i, p in enumerate(papers)}
        for link in links:
            src_idx = title_to_idx.get(link['source_title'])
            tgt_idx = title_to_idx.get(link['target_title'])
            if src_idx and tgt_idx:
                prompt += f"Paper [{src_idx}] is predicted to cite or build upon Paper [{tgt_idx}] (Confidence: {link['confidence']:.2f}).\n"
    else:
        prompt += "No strong citation relationships identified among the top retrieved set.\n"

    prompt += f"""
--- USER QUERY ---
{query}

--- RESPONSE FORMAT ---
Answer with academic synthesis and inline citations. End with a "References" section.
"""
    return prompt

def generate_streaming_rag_response(query: str):
    """Generates a streaming RAG response yielding chunks for SSE."""
    # 1. Get Graph Data
    graph_data = get_graph_context(query)
    if not graph_data or not graph_data.get("retrieved_papers"):
        yield "Based on the provided literature, I cannot answer this query."
        return

    # 2. Format Prompt
    prompt = format_prompt(graph_data)
    
    # 3. Call LLM with Stream=True
    try:
        response = model.generate_content(
            prompt,
            generation_config={
                "temperature": 0.2,
                "top_p": 0.8,
                "max_output_tokens": 1024
            },
            stream=True
        )
        
        for chunk in response:
            if chunk.text:
                yield chunk.text
                
    except Exception as e:
        yield f"\n[Generation Error: {str(e)}]"

def generate_rag_response(query: str):
    """Orchestrates the full pipeline and prints result (Non-streaming wrapper)."""
    # 1. Get Graph Data for logging
    graph_data = get_graph_context(query)
    if not graph_data or not graph_data.get("retrieved_papers"):
        print("Warning: No relevant papers retrieved.")
        return

    print("\nRetrieved Papers for Context:")
    for i, p in enumerate(graph_data["retrieved_papers"]):
        print(f"   {i+1}. {p['title']} ({p.get('year', 'N/A')})")

    print("\nGenerating Graph-Aware Response (Streaming Mode enabled)...")
    full_text = ""
    print("\n================ RAG RESPONSE ================\n")
    
    try:
        # Use the streaming generator to simulate a live experience in the CLI
        for chunk in generate_streaming_rag_response(query):
            full_text += chunk
            sys.stdout.write(chunk)
            sys.stdout.flush()
            
        with open("rag_output.txt", "w", encoding="utf-8") as f:
            f.write(full_text)
            
        print("\n\n==============================================\n")
        print("✅ Response saved safely to rag_output.txt")
        
    except Exception as e:
        print(f"Gemini Generation Failed: {e}")

if __name__ == "__main__":
    # Test with a query that triggers citation reasoning
    test_query = "How do GNN models like MoleculeNet utilize deep learning principles?"
    generate_rag_response(test_query)
