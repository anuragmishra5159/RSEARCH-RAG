"""
Graph Validation Script — RSEARCH-GNN-RAG
Validates the citation graph before GNN training.
Checks: nodes, edges, avg degree, largest component, degree distribution.
"""

import psycopg2
import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for Windows
import matplotlib.pyplot as plt
import networkx as nx
from collections import defaultdict, deque
from src.db.postgres import get_connection


def load_graph_from_db():
    """Load all internal citation edges from PostgreSQL."""
    conn = get_connection()
    cur = conn.cursor()

    # Load all paper_ids
    cur.execute("SELECT paper_id FROM papers;")
    all_papers = {row[0] for row in cur.fetchall()}

    # Load only INTERNAL edges (both endpoints in dataset)
    cur.execute("""
        SELECT citing_paper_id, cited_paper_id
        FROM citations
        WHERE citing_paper_id = ANY(%s)
          AND cited_paper_id  = ANY(%s);
    """, (list(all_papers), list(all_papers)))

    edges = cur.fetchall()
    cur.close()
    conn.close()

    return all_papers, edges


def compute_graph_stats(all_papers, edges):
    """Compute core graph statistics using NetworkX."""
    # Build NetworkX Directed Graph
    G = nx.DiGraph()
    G.add_nodes_from(all_papers)
    G.add_edges_from(edges)

    N = G.number_of_nodes()
    E = G.number_of_edges()

    # Average degree (undirected equivalent: 2*E / N)
    avg_degree = (2 * E) / N if N > 0 else 0

    # Largest connected component using weakly connected components
    if N > 0:
        components = list(nx.weakly_connected_components(G))
        largest_component_nodes = max(components, key=len)
        largest_component = len(largest_component_nodes)
        num_components = len(components)
        
        # Subgraph down to the largest component 
        # (Useful if we want to return it, though here we just want stats)
        # G_sub = G.subgraph(largest_component_nodes)
    else:
        largest_component = 0
        num_components = 0

    lcc_pct = (largest_component / N * 100) if N > 0 else 0

    out_degree = dict(G.out_degree())
    in_degree = dict(G.in_degree())

    return {
        "num_nodes": N,
        "num_edges": E,
        "avg_degree": round(avg_degree, 2),
        "largest_component": largest_component,
        "lcc_percent": round(lcc_pct, 2),
        "num_components": num_components,
        "out_degrees": list(out_degree.values()),
        "in_degrees": list(in_degree.values()),
        "in_degree_map": in_degree,
    }


def validate_graph(stats):
    """Check if graph meets minimum quality criteria."""
    print("\nGraph Summary")
    print("-------------")
    print(f"Total Papers (Nodes): {stats['num_nodes']}")
    print(f"Citation Links (Edges): {stats['num_edges']}")
    print(f"Average Degree: {stats['avg_degree']}")
    print(f"Largest Component: {int(round(stats['lcc_percent']))}%\n")

    print("Top cited papers:")
    in_degree_map = stats.get('in_degree_map', {})
    top_papers = sorted(in_degree_map.items(), key=lambda x: x[1], reverse=True)[:3]
    for pid, count in top_papers:
        print(f"{pid} -> {count} citations")

    print("\nGraph Validation Results")
    print("=" * 50)
    print(f"  Nodes              : {stats['num_nodes']:,}")
    print(f"  Edges              : {stats['num_edges']:,}")
    print(f"  Avg Degree         : {stats['avg_degree']}")
    print(f"  Components         : {stats['num_components']:,}")
    print(f"  Largest Component  : {stats['largest_component']:,} nodes ({stats['lcc_percent']}%)")
    print("=" * 50)

    passed = True

    if stats['avg_degree'] >= 3:
        print(f"  [PASS] Avg degree {stats['avg_degree']} >= 3")
    else:
        print(f"  [FAIL] Avg degree {stats['avg_degree']} < 3  (fetch more papers)")
        passed = False

    if stats['lcc_percent'] >= 60:
        print(f"  [PASS] LCC {stats['lcc_percent']}% >= 60%")
    else:
        print(f"  [FAIL] LCC {stats['lcc_percent']}% < 60%  (increase dataset)")
        passed = False

    if passed:
        print("\nGraph is VALID — ready for GNN training!")
    else:
        print("\nGraph does NOT meet criteria — consider expanding dataset.")

    return passed


def plot_degree_distribution(stats, out_path="degree_distribution.png"):
    """Save degree distribution histogram."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].hist(stats['out_degrees'], bins=50, color='steelblue', edgecolor='black')
    axes[0].set_title("Out-Degree Distribution (Citations Made)")
    axes[0].set_xlabel("Out-Degree")
    axes[0].set_ylabel("Count")
    axes[0].set_yscale('log')

    axes[1].hist(stats['in_degrees'], bins=50, color='darkorange', edgecolor='black')
    axes[1].set_title("In-Degree Distribution (Citations Received)")
    axes[1].set_xlabel("In-Degree")
    axes[1].set_ylabel("Count")
    axes[1].set_yscale('log')

    plt.suptitle("RSEARCH-GNN-RAG — Citation Graph Degree Distribution", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\nDegree distribution saved -> {out_path}")


if __name__ == "__main__":
    all_papers, edges = load_graph_from_db()

    stats = compute_graph_stats(all_papers, edges)
    validate_graph(stats)
    plot_degree_distribution(stats, out_path="degree_distribution.png")
