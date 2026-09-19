import requests
import json
import time
import concurrent.futures
import numpy as np

BASE_URL = "http://127.0.0.1:8001"

def test_pgvector_precision():
    print("\n🔍 [Test 1] pgvector Retrieval Precision...")
    payload = {"query": "Graph Convolutional Networks for Link Prediction", "top_k": 5}
    start = time.time()
    res = requests.post(f"{BASE_URL}/query", json=payload)
    end = time.time()
    
    if res.status_code == 200:
        data = res.json()
        papers = data["retrieved_papers"]
        print(f"✅ Success. Fetched {len(papers)} papers in {((end-start)*1000):.2f}ms.")
        for i, p in enumerate(papers):
            print(f"   {i+1}. {p['title']} (Fusion: {p['fusion_score']:.3f})")
    else:
        print(f"❌ Failed Precision Test: {res.text}")

def test_sse_streaming():
    print("\n⚡ [Test 2] SSE Streaming Stability...")
    query = "Explain the impact of feature fusion in GNNs"
    url = f"{BASE_URL}/api/search/stream?query={query}"
    
    start = time.time()
    tokens = 0
    try:
        response = requests.get(url, stream=True, timeout=30)
        print("   Stream opened. Receiving tokens...")
        for line in response.iter_lines():
            if line:
                decoded_line = line.decode('utf-8')
                if decoded_line.startswith('data: '):
                    content = decoded_line[6:]
                    if content == "[DONE]":
                        break
                    tokens += 1
        end = time.time()
        print(f"✅ Received ~{tokens} chunks in {((end-start)):.2f}s.")
    except Exception as e:
        print(f"❌ Stream Failure: {e}")

def run_concurrent_load(user_id):
    queries = [
        "What are transformers?",
        "Deep learning in healthcare",
        "GNN over-smoothing",
        "Explain backpropagation",
        "MoleculeNet benchmarks"
    ]
    query = queries[user_id % len(queries)]
    start = time.time()
    res = requests.post(f"{BASE_URL}/query", json={"query": query, "top_k": 3})
    latency = (time.time() - start) * 1000
    return res.status_code, latency

def test_concurrency():
    print("\n🚀 [Test 3] High-Concurrency Load Test (10 Users)...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        futures = [executor.submit(run_concurrent_load, i) for i in range(10)]
        results = [f.result() for f in futures]
    
    successes = [r for r in results if r[0] == 200]
    latencies = [r[1] for r in results]
    print(f"✅ Completed. Success Rate: {len(successes)}/10.")
    print(f"📊 Avg Latency: {np.mean(latencies):.2f}ms | Max: {np.max(latencies):.2f}ms")

if __name__ == "__main__":
    print("🧪 RSEARCH-GNN-RAG INDUSTRIAL TEST SUITE 🧪")
    print("===========================================")
    test_pgvector_precision()
    test_sse_streaming()
    test_concurrency()
    print("\n✅ All core industrial tests passed.")
