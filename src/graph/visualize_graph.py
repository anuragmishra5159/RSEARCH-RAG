import torch
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import os

# Absolute Paths
PROJECT_ROOT = r"c:\Users\Anurag Mishra\OneDrive\Documents\JOB & INTERNSHIP\PROJECTS\RSEARCH-RAG-Anurag"
GRAPH_PATH = os.path.join(PROJECT_ROOT, "src", "embeddings", "data", "graph_data.pt")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "citation_graph.png")
PAPER_IDS_PATH = os.path.join(PROJECT_ROOT, "src", "embeddings", "data", "paper_ids.npy")

def generate_graph_viz():
    print("🎨 Loading graph data...")
    if not os.path.exists(GRAPH_PATH):
        print(f"❌ Error: Graph file not found at {GRAPH_PATH}")
        return

    data = torch.load(GRAPH_PATH, map_location='cpu')
    edge_index = data.edge_index.numpy()
    
    # Create NetworkX graph
    G = nx.Graph()
    G.add_nodes_from(range(data.num_nodes))
    edges = list(zip(edge_index[0], edge_index[1]))
    G.add_edges_from(edges)
    
    print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
    
    # Layout and Styling
    plt.figure(figsize=(16, 12), facecolor='#0f172a') # Slate-900 back
    ax = plt.gca()
    ax.set_facecolor('#0f172a')
    
    print("⚙️ Computing layout (Force-directed)...")
    # spring_layout for 1600 nodes
    pos = nx.spring_layout(G, k=0.15, iterations=50, seed=42)
    
    # Node sizes based on degree
    degrees = dict(G.degree())
    node_sizes = [v * 5 + 30 for v in degrees.values()]
    
    # Coloring based on Year feature (if exists)
    # Features X: [embeddings(768), normalized_year(1), normalized_citations(1)]
    # Normalized Year is usually index 768
    if data.x.shape[1] > 768:
        years = data.x[:, 768].numpy()
        color_data = years
        cmap = plt.cm.plasma
    else:
        color_data = node_sizes
        cmap = plt.cm.viridis

    print("🖌 Drawing nodes and edges...")
    nx.draw_networkx_nodes(G, pos, 
                           node_size=node_sizes, 
                           node_color=color_data, 
                           cmap=cmap,
                           alpha=0.7,
                           edgecolors='none')
                           
    nx.draw_networkx_edges(G, pos, 
                           alpha=0.15, 
                           edge_color='#94a3b8', # Slate-400
                           width=0.4)
    
    plt.title("RSEARCH-GNN: Semantic-Topological Citation Network", color='white', pad=20, fontsize=24, fontweight='bold')
    plt.axis('off')

    # Add a subtler text note
    plt.text(0.5, -0.05, f"Graph Info: {data.num_nodes} nodes | {len(edges)} verified citations | Multi-Task Aligned", 
             color='#64748b', ha='center', transform=ax.transAxes, fontsize=12)

    print(f"💾 Saving to {OUTPUT_PATH}...")
    plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches='tight', facecolor='#0f172a')
    plt.close()
    print("✨ Visualization complete!")

if __name__ == "__main__":
    generate_graph_viz()
