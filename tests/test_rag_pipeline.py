import requests
import json
import os
from dotenv import load_dotenv
import google.generativeai as genai
from src.api.rag_agent import format_prompt

# Config
load_dotenv('src/config/.env')
genai.configure(api_key=os.getenv('GEMINI_API_KEY'))
model = genai.GenerativeModel('models/gemini-3.1-flash-lite-preview')

# In-domain Query
query = 'What is MoleculeNet and how does it benchmark machine learning for molecular properties?'

print(f'--- IN-DOMAIN QUERY TEST ---')
print(f'Query: {query}\n')

# 1. FAISS + GNN Backend Test
try:
    response = requests.post('http://127.0.0.1:8000/query', json={'query': query, 'top_k': 5})
    response.raise_for_status()
    graph_data = response.json()
except Exception as e:
    print(f"❌ Backend Error: {e}")
    exit(1)

print(f'[VECTOR DB & GNN RETRIEVAL SUCCESS]')
for i, p in enumerate(graph_data['retrieved_papers']):
    print(f"{i+1}. {p['title'][:70]}...")
    print(f"   (Fusion Score: {p['fusion_score']:.3f} | Actual Citations: {p['actual_citations']})")

print(f'\n[STRUCTURAL LINKS PREDICTED]')
if graph_data['predicted_links']:
    for link in graph_data['predicted_links'][:3]:
         print(f"- {link['source_title'][:40]} -> {link['target_title'][:40]} (Conf: {link['confidence']:.2f})")
else:
    print('- No links predicted for this sub-graph.')

# 2. LLM Synthesis Test
prompt = format_prompt(graph_data)
print('\n[LLM GENERATION IN PROGRESS...]')

try:
    ans = model.generate_content(prompt).text
    with open('pipeline_test.txt', 'w', encoding='utf-8') as f:
        f.write(ans)
    
    print('\n--- GENERATED RAG REVIEW ---')
    print(ans.encode('utf-8').decode('ascii', 'ignore'))
    print('\n✅ Test complete. Output saved to pipeline_test.txt')
except Exception as e:
    print(f"❌ LLM Error: {e}")
