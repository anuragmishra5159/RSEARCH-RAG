import numpy as np
import psycopg2
from pgvector.psycopg2 import register_vector
import os
from dotenv import load_dotenv

load_dotenv('src/config/.env')

def migrate():
    # Load embeddings and paper IDs
    embeddings_path = 'src/embeddings/data/embeddings.npy'
    paper_ids_path = 'src/embeddings/data/paper_ids.npy'
    
    print("Loading embeddings...")
    embeddings = np.load(embeddings_path)
    paper_ids = np.load(paper_ids_path)
    
    print(f"Loaded {len(paper_ids)} paper IDs and {embeddings.shape} embeddings.")

    # Connect to DB
    conn = psycopg2.connect(
        host=os.getenv("DB_HOST", "localhost"),
        database=os.getenv("DB_NAME", "RagDB"),
        user=os.getenv("DB_USER", "postgres"),
        password=os.getenv("DB_PASSWORD", "Anurag@11")
    )
    conn.autocommit = True
    cur = conn.cursor()
    
    # Register vector type
    register_vector(conn)
    
    print("Adding embedding column to papers table...")
    try:
        cur.execute("ALTER TABLE papers ADD COLUMN IF NOT EXISTS embedding vector(768);")
    except Exception as e:
        print(f"Column add info: {e}")

    print("Migrating embeddings (this may take a few seconds)...")
    success_count = 0
    for pid, emb in zip(paper_ids, embeddings):
        try:
            cur.execute("UPDATE papers SET embedding = %s WHERE paper_id = %s", (emb, pid))
            success_count += 1
            if success_count % 500 == 0:
                print(f"Migrated {success_count}...")
        except Exception as e:
            print(f"Failed to migrate paper {pid}: {e}")
            
    print(f"Completed! Successfully migrated {success_count} embeddings.")
    
    cur.close()
    conn.close()

if __name__ == "__main__":
    migrate()
