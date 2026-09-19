import requests
import json
import os
import sys

# Ensure we can import from src
sys.path.append(os.getcwd())

from src.api.rag_agent import generate_rag_response

test_queries = [
    "What are the core architectures and training methods for Large Language Models?",
    "How is machine learning applied to lung cancer detection in clinical settings?",
    "Explain the fusion of semantic and structural information in citation networks.",
    "What are the latest breakthroughs in cold fusion energy research?", # Out of domain / Hallucination check
    "Can you explain the Entity-Relationship model in Database Management Systems?"
]

def run_stress_test():
    print(f"🚀 Starting Multi-Query Stress Test (Total: {len(test_queries)})\n")
    
    for i, query in enumerate(test_queries):
        print(f"\n--- TEST CASE {i+1}: {query} ---")
        generate_rag_response(query)
        print("-" * 50)

if __name__ == "__main__":
    run_stress_test()
