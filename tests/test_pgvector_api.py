import requests
import json

def test_query():
    url = "http://127.0.0.1:8000/query"
    payload = {
        "query": "Advancements in Natural Language Processing",
        "top_k": 5
    }
    
    try:
        response = requests.post(url, json=payload)
        if response.status_code == 200:
            print("Success! pgvector retrieval is working.")
            data = response.json()
            print(f"Retrieved {len(data['retrieved_papers'])} papers.")
            for i, p in enumerate(data['retrieved_papers']):
                print(f"  {i+1}. {p['title']} (Score: {p['fusion_score']:.4f})")
        else:
            print(f"Error {response.status_code}: {response.text}")
    except Exception as e:
        print(f"Failed: {e}")

if __name__ == "__main__":
    test_query()
