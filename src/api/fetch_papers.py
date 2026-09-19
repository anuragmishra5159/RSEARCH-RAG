import requests
import time
from dotenv import load_dotenv
import os

load_dotenv("src/config/.env")

API_KEY = os.getenv("S2_API_KEY")
if not API_KEY:
    raise ValueError("API key not found. Check your .env file.")

BASE_URL = "https://api.semanticscholar.org/graph/v1/paper/search"

headers = {
    "x-api-key": API_KEY
}

# Multiple targeted CS queries to maximize unique paper coverage
CS_QUERIES = [
    "deep learning neural networks",
    "natural language processing transformers",
    "graph neural networks",
    "computer vision image recognition",
    "reinforcement learning",
    "database systems query optimization",
    "distributed systems cloud computing",
    "machine learning algorithms",
    "large language models",
    "knowledge graphs embeddings",
]


def fetch_cs_papers(limit=1500):
    papers = []
    seen_ids = set()
    batch_size = 50
    per_query_limit = limit // len(CS_QUERIES) + 50  # slight overshoot per query

    for query in CS_QUERIES:
        if len(papers) >= limit:
            break

        print(f"\n🔍 Fetching query: '{query}'")

        params = {
            "query": query,
            "fields": "paperId,title,abstract,year,citationCount,referenceCount,fieldsOfStudy"
        }

        # Semantic Scholar allows max offset of 1000 per query
        for offset in range(0, min(per_query_limit, 1000), batch_size):
            if len(papers) >= limit:
                break

            params["limit"] = batch_size
            params["offset"] = offset

            max_retries = 3
            backoff = 2
            response = None

            for attempt in range(max_retries):
                try:
                    response = requests.get(BASE_URL, headers=headers, params=params, timeout=15)
                except requests.RequestException as e:
                    print(f"  Request error: {e}. Retrying in {backoff}s...")
                    time.sleep(backoff)
                    backoff *= 2
                    continue

                if response.status_code == 200:
                    break
                elif response.status_code == 429:
                    wait = backoff * (2 ** attempt)
                    print(f"  Rate limited (429). Waiting {wait}s...")
                    time.sleep(wait)
                    continue
                else:
                    print(f"  Error {response.status_code}: {response.text[:100]}")
                    break

            if response is None or response.status_code != 200:
                break

            data = response.json()
            batch = data.get("data", [])

            if not batch:
                break

            added = 0
            for paper in batch:
                pid = paper.get("paperId")
                if pid and pid not in seen_ids:
                    if "Computer Science" in (paper.get("fieldsOfStudy") or []):
                        if paper.get("abstract"):  # skip papers with no abstract
                            papers.append(paper)
                            seen_ids.add(pid)
                            added += 1

            print(f"  Offset {offset}: +{added} new papers (total: {len(papers)})")
            time.sleep(1)  # respect 1 req/sec rate limit

    print(f"\n✅ Total unique CS papers fetched: {len(papers)}")
    return papers[:limit]


if __name__ == "__main__":
    results = fetch_cs_papers(limit=1500)
    print(f"Fetched {len(results)} papers")