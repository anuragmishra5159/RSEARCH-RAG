import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

fig, ax = plt.subplots(figsize=(28, 14), dpi=300)
ax.set_xlim(0, 32)
ax.set_ylim(0, 16)
ax.axis('off')

# ==========================================
# Helpers
# ==========================================
def draw_dashed_area(x, y, w, h, border, bg, text, txt_off=0.5):
    rect = patches.Rectangle((x, y), w, h, linewidth=2.5, edgecolor=border, 
                             facecolor=bg, linestyle='--', zorder=1)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h - txt_off, text, ha='center', va='center', 
            fontsize=18, fontweight='bold', color=border, zorder=5)

def draw_box(cx, cy, w, h, bg, border, text, txt_col='#222', fs=13, p_style="round,pad=0.1"):
    x, y = cx - w/2, cy - h/2
    rect = patches.FancyBboxPatch((x, y), w, h, boxstyle=p_style, 
                                  linewidth=2.0, edgecolor=border, 
                                  facecolor=bg, zorder=3)
    ax.add_patch(rect)
    ax.text(cx, cy, text, ha='center', va='center', 
            fontsize=fs, fontweight='bold', color=txt_col, zorder=5, wrap=True)

def draw_cylinder(cx, cy, w, h, bg, border, text):
    # Top ellipse
    top = patches.Ellipse((cx, cy + h/2), w, h*0.3, edgecolor=border, facecolor=bg, lw=2, zorder=4)
    # Bottom ellipse
    bot = patches.Ellipse((cx, cy - h/2), w, h*0.3, edgecolor=border, facecolor=bg, lw=2, zorder=2)
    # Body
    body = patches.Rectangle((cx - w/2, cy - h/2), w, h, edgecolor='none', facecolor=bg, zorder=3)
    # Side lines
    ax.plot([cx-w/2, cx-w/2], [cy-h/2, cy+h/2], color=border, lw=2, zorder=4)
    ax.plot([cx+w/2, cx+w/2], [cy-h/2, cy+h/2], color=border, lw=2, zorder=4)
    ax.add_patch(bot)
    ax.add_patch(body)
    ax.add_patch(top)
    ax.text(cx, cy, text, ha='center', va='center', fontsize=12, fontweight='bold', color='#333', zorder=5)

def draw_path(path, color="#444", ls='-', lw=2.5, arrow=True):
    for i in range(len(path)-2):
        ax.plot([path[i][0], path[i+1][0]], [path[i][1], path[i+1][1]], color=color, ls=ls, lw=lw, zorder=2)
    p1, p2 = path[-2], path[-1]
    if arrow:
        ax.annotate('', xy=p2, xytext=p1, arrowprops=dict(arrowstyle="->,head_width=0.7,head_length=0.9", color=color, lw=lw, ls=ls), zorder=2)
    else:
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, ls=ls, lw=lw, zorder=2)

def draw_plus(cx, cy):
    circ = patches.Circle((cx, cy), radius=0.4, edgecolor='#333', facecolor='white', lw=2.5, zorder=4)
    ax.add_patch(circ)
    ax.plot([cx-0.25, cx+0.25], [cy, cy], color='#333', lw=2.5, zorder=5)
    ax.plot([cx, cx], [cy-0.25, cy+0.25], color='#333', lw=2.5, zorder=5)

# ==========================================
# Module 1: Offline Graph & Indexing (Top)
# ==========================================
draw_dashed_area(1.0, 9.5, 17.0, 5.5, '#5D6D7E', '#EAECEE', "Offline Knowledge Ingestion Phase")

# Ingestion Database
draw_cylinder(3.5, 12.0, 3.0, 2.5, '#F9E79F', '#D4AC0D', "Semantic\nScholar\nDataset\n(PostgreSQL)")

# Path splitting into Topology / Text
draw_path([(5.0, 12.0), (6.5, 13.5)])
draw_path([(5.0, 12.0), (6.5, 10.5)])

# Upper branch: Graph Topology
draw_box(8.5, 13.5, 3.5, 1.5, '#FFFFFF', '#34495E', "Extract Citation\nEdge Network")
draw_path([(10.25, 13.5), (12.0, 13.5)])
draw_box(14.0, 13.5, 3.5, 1.5, '#E8F6F3', '#1ABC9C', "Sub-Graph\nAdjacency Matrix")

# Lower branch: Semantic Processing
draw_box(8.5, 10.5, 3.5, 1.5, '#FFFFFF', '#34495E', "Paper Title &\nAbstract Text")
draw_path([(10.25, 10.5), (11.5, 10.5)])
draw_box(13.0, 10.5, 2.5, 1.5, '#EBF5FB', '#2E86C1', "SciBERT\nEncoder")
draw_path([(14.25, 10.5), (15.5, 10.5)])
draw_cylinder(16.5, 10.5, 1.8, 1.6, '#FADBD8', '#E74C3C', "FAISS\nIndex")

# ==========================================
# Module 2: Retrieval & Semantic Gating (Bottom Left)
# ==========================================
draw_dashed_area(1.0, 1.5, 17.0, 7.0, '#2E86C1', '#F4F6F7', "Query Retrieval & Semantic Gating")

draw_box(3.5, 5.0, 3.0, 1.5, '#FFFFFF', '#2E86C1', "User Query $q$", fs=15)
draw_path([(5.0, 5.0), (6.5, 5.0)])
draw_box(8.0, 5.0, 2.5, 1.5, '#EBF5FB', '#2E86C1', "SciBERT\nEncoder")
draw_path([(9.25, 5.0), (10.5, 5.0)])

# FAISS Similarity Search
draw_box(12.5, 5.0, 3.5, 1.5, '#FDEDEC', '#E74C3C', "FAISS Top-100\nSimilarity Search")

# The offline index linking to the search
draw_path([(16.5, 9.4), (16.5, 7.5), (12.5, 7.5), (12.5, 5.75)], color="#E74C3C", ls="--")
ax.text(14.5, 7.8, "Index Broadcast", fontsize=11, color="#E74C3C", fontweight='bold')

# Semantic Gating -> Output Candidate Set
draw_path([(14.25, 5.0), (15.5, 5.0)])
draw_box(14.5, 3.0, 3.5, 1.2, '#FEF9E7', '#F1C40F', "Semantic Gate:\nCosine $\geq$ 85%", fs=12)
draw_path([(14.25, 5.0), (14.5, 5.0), (14.5, 3.6)], ls=":")

draw_box(17.5, 5.0, 3.5, 1.7, '#EBF5FB', '#34495E', "Top-100 Candidate\nSub-Graph Nodes", fs=13)

# ==========================================
# Module 3: Structural Re-Ranking GNN (Right Side)
# ==========================================
draw_dashed_area(19.0, 7.5, 12.0, 7.5, '#1ABC9C', '#E8F8F5', "Structural Re-Ranking")

# Inputs coming from Top-100 and Adjacency
draw_path([(19.25, 5.0), (22.0, 5.0), (22.0, 8.5)]) 
# Adjacency matrix flowing across
draw_path([(15.75, 13.5), (25.0, 13.5), (25.0, 12.5)])

draw_box(22.0, 10.0, 4.0, 1.5, '#FFFFFF', '#34495E', "Candidate Set\nFeature Matrix $X$")
draw_box(26.5, 10.0, 4.0, 1.5, '#FFFFFF', '#34495E', "Local Adjacency\nMatrix $E$")

draw_path([(22.0, 10.75), (22.0, 11.5), (23.5, 11.5)])
draw_path([(26.5, 10.75), (26.5, 11.5), (25.5, 11.5)])

# Multi-Task GNN execution
draw_box(24.5, 12.0, 4.5, 2.0, '#D4EFDF', '#1E8449', "Multi-Task Fusion GNN\n(GraphSAGE + Skip Connection)", fs=13)
draw_path([(24.5, 11.0), (24.5, 10.25)])

# Structural Score
draw_box(24.5, 9.0, 4.5, 1.5, '#D4EFDF', '#117A65', "Output: Influence \& \nLink Probability ($S_{str}$)", fs=13)

# ==========================================
# Module 4: Synthesis Generation (Bottom Right)
# ==========================================
draw_dashed_area(19.0, 1.5, 12.0, 5.5, '#E67E22', '#FCF3CF', "LLM Synthesis Generation")

# Fusion Logic
draw_path([(24.5, 8.25), (24.5, 6.25)]) # S_str down
draw_path([(19.25, 4.5), (21.5, 4.5), (21.5, 5.25)]) # S_sem down

draw_box(24.5, 5.5, 5.0, 1.5, '#FFFFFF', '#E67E22', "Alpha-Beta Rank Fusion\n$0.9 \cdot S_{sem} + 0.1 \cdot S_{str}$")

# Top-K
draw_path([(24.5, 4.75), (24.5, 3.5)])
draw_box(24.5, 3.0, 3.5, 1.5, '#FFFFFF', '#E67E22', "Top-K Contextual\nDocuments")

# Query to LLM
draw_path([(4.5, 4.25), (4.5, 2.0), (22.0, 2.0), (22.0, 3.0)])
ax.text(12.0, 2.2, "Raw User Query String", fontsize=12, fontweight="bold", color="#34495E")

# LLM Generation
draw_plus(24.5, 1.5)
draw_path([(24.5, 2.25), (24.5, 1.9)])
draw_path([(22.0, 2.0), (24.1, 2.0)], ls="--") # Query to plus

draw_path([(24.9, 1.5), (26.5, 1.5)])
draw_box(28.5, 1.5, 3.5, 1.5, '#F5EEF8', '#8E44AD', "Retrieval-Augmented\nGeneration (LLM)")

# Final 
draw_path([(28.5, 2.25), (28.5, 3.5)])
draw_box(28.5, 4.5, 3.5, 1.5, '#E8DAEF', '#6C3483', "Final Grounded\nAnswer Response")

# ==========================================
# Global Title
# ==========================================
plt.suptitle("End-to-End RSEARCH-GNN-RAG Architecture", fontsize=26, fontweight='bold', y=0.96)

# Save
plt.tight_layout()
os.makedirs("figures", exist_ok=True)
out_path = os.path.join("figures", "system_architecture.png")
fig.savefig(out_path, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"Generated beautifully integrated RAG architecture at: {out_path}")
