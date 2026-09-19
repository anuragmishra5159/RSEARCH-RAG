import requests
import time
from dotenv import load_dotenv
import os
from src.db.postgres import get_connection

load_dotenv("src/config/.env")

API_KEY = os.getenv("S2_API_KEY")
if not API_KEY:
    raise ValueError("API key not found. Check your .env file.")

BASE_URL = "https://api.semanticscholar.org/graph/v1/paper/"
headers = {"x-api-key": API_KEY}


def fetch_references():
    conn = get_connection()
    cur = conn.cursor()

    # Fetch ALL paper_ids from DB
    cur.execute("SELECT paper_id FROM papers ORDER BY paper_id;")
    paper_ids = [row[0] for row in cur.fetchall()]
    total = len(paper_ids)
    print(f"📄 Total papers to process: {total}")

    processed = 0
    edges_added = 0

    for paper_id in paper_ids:
        url = f"{BASE_URL}{paper_id}"
        params = {"fields": "references.paperId"}

        max_retries = 3
        backoff = 2
        response = None

        for attempt in range(max_retries):
            try:
                response = requests.get(url, headers=headers, params=params, timeout=15)
            except requests.RequestException as e:
                print(f"  ⚠ Request error for {paper_id}: {e}")
                time.sleep(backoff)
                backoff *= 2
                continue

            if response.status_code == 200:
                break
            elif response.status_code == 429:
                wait = backoff * (2 ** attempt)
                print(f"  ⏳ Rate limited. Sleeping {wait}s...")
                time.sleep(wait)
                continue
            elif response.status_code == 404:
                print(f"  ✗ Not found: {paper_id}")
                break
            else:
                print(f"  ✗ Error {response.status_code} for {paper_id}")
                break

        if response is None or response.status_code != 200:
            processed += 1
            continue

        data = response.json()
        references = data.get("references") or []

        batch_edges = 0
        for ref in references:
            target_id = ref.get("paperId")
            if target_id:
                cur.execute("""
                    INSERT INTO citations (citing_paper_id, cited_paper_id)
                    VALUES (%s, %s)
                    ON CONFLICT DO NOTHING;
                """, (paper_id, target_id))
                batch_edges += 1

        edges_added += batch_edges
        processed += 1

        # Commit every 50 papers to avoid memory buildup
        if processed % 50 == 0:
            conn.commit()
            print(f"  ✅ [{processed}/{total}] Processed | Citations so far: {edges_added}")

        time.sleep(1)  # respect 1 req/sec rate limit

    # Final commit
    conn.commit()
    cur.close()
    conn.close()

    print(f"\n🏁 Reference extraction complete!")
    print(f"   Papers processed : {processed}")
    print(f"   Citation edges   : {edges_added}")


if __name__ == "__main__":
    fetch_references()
