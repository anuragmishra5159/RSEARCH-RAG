import psycopg2
import os
from dotenv import load_dotenv

load_dotenv('src/config/.env')

def check_pgvector():
    try:
        conn = psycopg2.connect(
            host=os.getenv("DB_HOST", "localhost"),
            database=os.getenv("DB_NAME", "RagDB"),
            user=os.getenv("DB_USER", "postgres"),
            password=os.getenv("DB_PASSWORD", "Anurag@11")
        )
        conn.autocommit = True
        cur = conn.cursor()
        
        # Check if vector extension is available
        cur.execute("SELECT * FROM pg_extension WHERE extname = 'vector';")
        ext = cur.fetchone()
        
        if ext:
            print("Status: pgvector is already installed.")
        else:
            print("Status: pgvector is NOT installed. Attempting to enable...")
            try:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                conn.commit()
                print("Status: pgvector enabled successfully.")
            except Exception as e:
                print(f"Error: Could not enable pgvector. {e}")
        
        # Check paper count
        cur.execute("SELECT COUNT(*) FROM papers;")
        count = cur.fetchone()[0]
        print(f"Paper Count: {count}")
        
        cur.close()
        conn.close()
    except Exception as e:
        print(f"Connection Error: {e}")

if __name__ == "__main__":
    check_pgvector()
