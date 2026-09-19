import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ==========================================
# Setup Figure & Canvas
# ==========================================
fig, ax = plt.subplots(figsize=(20, 11), dpi=300)
ax.set_xlim(0, 22)
ax.set_ylim(0, 12)
ax.axis('off')

# ==========================================
# Helper Drawing Functions
# ==========================================
def draw_dashed_box(x, y, w, h, bg_color, border_color, text, text_y_offset=0.4, title_color='#333333'):
    rect = patches.Rectangle((x, y), w, h, linewidth=2.0, edgecolor=border_color, 
                             facecolor=bg_color, linestyle='--', zorder=1)
    ax.add_patch(rect)
    ax.text(x + w/2, y + h - text_y_offset, text, ha='center', va='center', 
            fontsize=16, fontweight='bold', color=title_color, zorder=5)

def draw_solid_box(cx, cy, w, h, bg_color, border_color, text, fontsize=12, text_color='#222222', style="round,pad=0.1"):
    x, y = cx - w/2, cy - h/2
    rect = patches.FancyBboxPatch((x, y), w, h, boxstyle=style, 
                                  linewidth=2.0, edgecolor=border_color, 
                                  facecolor=bg_color, zorder=2)
    ax.add_patch(rect)
    ax.text(cx, cy, text, ha='center', va='center', 
            fontsize=fontsize, fontweight='bold', color=text_color, zorder=5, wrap=True)

def draw_path(path, color="#555555", ls='-', lw=2.5, end_arrow=True):
    for i in range(len(path)-2):
        ax.plot([path[i][0], path[i+1][0]], [path[i][1], path[i+1][1]], color=color, ls=ls, lw=lw, zorder=1)
    p1, p2 = path[-2], path[-1]
    if end_arrow:
        ax.annotate('', xy=p2, xytext=p1, arrowprops=dict(arrowstyle="->,head_width=0.8,head_length=1.0", color=color, lw=lw, ls=ls), zorder=1)
    else:
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, ls=ls, lw=lw, zorder=1)

def draw_concat(cx, cy):
    radius = 0.35
    circ = patches.Circle((cx, cy), radius=radius, edgecolor='#333', facecolor='white', lw=2.0, zorder=4)
    ax.add_patch(circ)
    ax.plot([cx-0.2, cx+0.2], [cy, cy], color='#333', lw=2.0, zorder=5)
    ax.plot([cx, cx], [cy-0.2, cy+0.2], color='#333', lw=2.0, zorder=5)
    return radius

# ==========================================
# Top Panel: Baseline GNN (The Architecture of Failure)
# ==========================================
draw_dashed_box(0.5, 6.2, 20.5, 4.8, '#F9EBEA', '#E74C3C', "Baseline GNN Model: The Over-Smoothing Problem", title_color="#900C3F")

# Inputs
draw_solid_box(3.0, 8.5, 2.5, 1.5, '#FFFFFF', '#34495E', "Raw Text\nFeatures\n(Sharp, Distinct)")
draw_solid_box(3.0, 7.0, 2.5, 1.0, '#FFFFFF', '#34495E', "Graph\nAdjacency")

# Processing
draw_path([(4.25, 8.5), (5.5, 8.5)])
draw_path([(4.25, 7.0), (6.5, 7.0), (6.5, 8.0)])

draw_solid_box(7.5, 8.5, 4.0, 1.5, '#FDEDEC', '#E74C3C', "Iterative\nNeighbourhood Aggregation\n(GCN / standard GraphSAGE)")

# The Problem
draw_path([(9.5, 8.5), (12.5, 8.5)], color="#E74C3C", lw=3.0)
ax.text(11.0, 8.8, "Averages features with\nneighbouring nodes", ha='center', fontsize=11, color="#C0392B", fontweight='bold')

# Collapse Output
draw_solid_box(14.5, 8.5, 3.5, 1.8, '#EAEDED', '#95A5A6', "Smoothed Features\n(Blurred, Indistinguishable)", text_color="#7F8C8D")

# Task Failure
draw_path([(16.25, 8.5), (17.5, 8.5)], color="#E74C3C")
draw_solid_box(18.5, 8.5, 1.2, 1.2, '#FDEDEC', '#E74C3C', "FAIL", text_color="#C0392B", style="circle,pad=0.1")

# ==========================================
# Bottom Panel: Multi-Task Fusion (The Solution)
# ==========================================
draw_dashed_box(0.5, 1.2, 20.5, 4.8, '#EAF2F8', '#2980B9', "Proposed Multi-Task Fusion GNN: Feature Preservation", title_color="#154360")

# Inputs
draw_solid_box(3.0, 3.5, 2.5, 1.5, '#FFFFFF', '#34495E', "Raw Text\nFeatures\n(Sharp, Distinct)")
draw_solid_box(3.0, 2.0, 2.5, 1.0, '#FFFFFF', '#34495E', "Graph\nAdjacency")

# Processing
draw_path([(4.25, 3.5), (5.5, 3.5)])
draw_path([(4.25, 2.0), (6.5, 2.0), (6.5, 3.0)])

draw_solid_box(7.5, 3.5, 4.0, 1.5, '#E8F8F5', '#1ABC9C', "Iterative\nGraphSAGE Aggregation\n(Learns Topology)")

# Pathway 1: Blurred features
draw_path([(9.5, 3.5), (12.5, 3.5)])

# Pathway 2: Skip Connection
draw_path([(4.25, 4.5), (4.25, 5.0), (12.85, 5.0), (12.85, 3.85)], color="#E74C3C", ls="--", lw=3.0)
ax.text(8.5, 5.2, "Textual Skip Connection (Bypasses Aggregation Blur)", ha='center', fontsize=12, color="#C0392B", fontweight='bold')

# Concatenation
draw_concat(12.85, 3.5)

# Output
draw_path([(13.2, 3.5), (14.5, 3.5)], color="#2980B9", lw=3.0)
draw_solid_box(16.5, 3.5, 3.5, 1.8, '#D4EFDF', '#229954', "Fused Output Vector\n[ Topology || Sharp Text ]", text_color="#145A32")

# Task Success
draw_path([(18.25, 3.8), (19.0, 4.5)], color="#229954")
draw_solid_box(19.5, 4.5, 1.0, 1.0, '#D4EFDF', '#229954', "Link\nPred", fontsize=10)

draw_path([(18.25, 3.2), (19.0, 2.5)], color="#229954")
draw_solid_box(19.5, 2.5, 1.0, 1.0, '#D4EFDF', '#229954', "Regress", fontsize=10)

# ==========================================
# Overall Title
# ==========================================
plt.suptitle("Conceptual Architecture Comparison: Solving the Over-Smoothing Collapse", fontsize=20, fontweight='bold', y=0.96)

# Save
plt.tight_layout()
os.makedirs("figures", exist_ok=True)
out_path = os.path.join("figures", "oversmoothing_explanation.png")
fig.savefig(out_path, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"Generated comparison diagram at: {out_path}")
