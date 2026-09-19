import requests
import json
import sys

q = 'Chain of Thought Prompting Elicits Reasoning in Large Language Models'
print('1. Testing /query (Semantic Search + GNN Fusion)...')
try:
    res = requests.post('http://127.0.0.1:8000/query', json={'query': q, 'top_k': 3})
    res.raise_for_status()
    data = res.json()
    print('✅ /query success!')
    for p in data['retrieved_papers']:
        print(f"   - {p['title']} (Fusion Score: {p['fusion_score']:.4f})")
except Exception as e:
    print('❌ /query failed:', e)
    sys.exit(1)

print('\n2. Testing /api/search/stream (LLM Synthesis)...')
try:
    with requests.get(f'http://127.0.0.1:8000/api/search/stream?query={q}', stream=True) as r:
        r.raise_for_status()
        full_text = ""
        for line in r.iter_lines():
            if line:
                decoded_line = line.decode('utf-8')
                if decoded_line.startswith('data: '):
                    chunk = json.loads(decoded_line[6:])
                    if chunk == '[DONE]':
                        print('\n\n✅ /api/search/stream success (Stream closed normally).')
                        break
                    sys.stdout.write(chunk)
                    sys.stdout.flush()
                    full_text += chunk
        
        if "Based on the provided literature" in full_text:
            print("\n⚠️ Note: The model performed a mandatory refusal. This means retrieval didn't find the exact context.")
        elif len(full_text) > 10:
            print("\n\n✅ LLM synthesized successfully leveraging RAG.")
            
except Exception as e:
    print('\n❌ /api/search/stream failed:', e)
