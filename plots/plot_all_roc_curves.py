"""
Full ROC Curve Suite — RSEARCH-GNN-RAG
Generates:
  1. One individual ROC curve PNG per model (5 files)
  2. One combined 2x3 subplot grid (all models + combined)
  3. One standalone combined ROC curve (all 5 on one axes)
"""
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import roc_auc_score, roc_curve
import os

from src.models.gcn import GCNLinkPredictor
from src.models.graphsage import SAGELinkPredictor
from src.models.gat import GATLinkPredictor
from src.models.ffn import FFNLinkPredictor
from src.models.multitask_gnn import MultiTaskGNN
from src.models.dataset import load_and_split_data

# ── Config ─────────────────────────────────────────────────────────────────────
OUTPUT_DIR = "model_roc_plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

PALETTE = {
    "FFN Baseline":          "#10B981",   # emerald
    "GCN":                   "#60A5FA",   # blue
    "GraphSAGE":             "#F59E0B",   # amber
    "GAT":                   "#F87171",   # red
    "MultiTask GNN (Ours)":  "#A78BFA",   # violet
}

BG_DEEP    = "#030712"
BG_SURFACE = "#0f172a"
GRID_COLOR = "#1e293b"
MUTED_TEXT = "#94a3b8"

# ── Data ────────────────────────────────────────────────────────────────────────
def load_data():
    device = torch.device('cpu')
    data = load_and_split_data()
    full_x      = data['x'].to(device)
    train_pos   = data['train_pos'].to(device)
    test_pos    = data['test_pos'].to(device)
    test_neg    = data['test_neg'].to(device)
    test_edges  = torch.cat([test_pos, test_neg], dim=-1)
    test_labels = torch.cat([
        torch.ones(test_pos.size(1)),
        torch.zeros(test_neg.size(1))
    ]).cpu().numpy()
    return device, full_x, train_pos, test_edges, test_labels


def get_scores(model, mtype, full_x, train_pos, test_edges):
    model.eval()
    with torch.no_grad():
        if mtype == "ffn":
            logits = model(full_x, test_edges).cpu()
        elif mtype == "multitask":
            xi = torch.cat([full_x[:, :768], full_x[:, 769:]], dim=1)
            logits, _ = model(xi, train_pos, test_edges)
            logits = logits.cpu()
        else:
            logits = model(full_x, train_pos, test_edges).cpu()
        return torch.sigmoid(logits).numpy()


# ── Shared axes styling ─────────────────────────────────────────────────────────
def style_ax(ax, title, color):
    ax.set_facecolor(BG_SURFACE)
    ax.set_xlabel("False Positive Rate", fontsize=10, color=MUTED_TEXT, labelpad=6)
    ax.set_ylabel("True Positive Rate",  fontsize=10, color=MUTED_TEXT, labelpad=6)
    ax.set_title(title, fontsize=12, fontweight='bold', color='#F8FAFC', pad=10)
    ax.tick_params(colors='#475569', labelsize=8)
    ax.spines['bottom'].set_color(GRID_COLOR)
    ax.spines['left'].set_color(GRID_COLOR)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.08, color='#94A3B8')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    # Diagonal baseline
    ax.plot([0, 1], [0, 1], color='#334155', lw=1, ls='--', alpha=0.6)


def plot_single_roc(ax, fpr, tpr, auc, name, color):
    ax.fill_between(fpr, tpr, alpha=0.08, color=color)
    ax.plot(fpr, tpr, color=color, lw=2.5,
            label=f"AUC = {auc:.4f}")
    # Mark the operating point (threshold=0.5 proxy: closest to top-left)
    dist = np.sqrt(fpr**2 + (1-tpr)**2)
    best_idx = np.argmin(dist)
    ax.scatter(fpr[best_idx], tpr[best_idx],
               color=color, s=70, zorder=5, edgecolors='white', lw=1)
    ax.legend(loc='lower right', fontsize=9,
              framealpha=0.15, facecolor=BG_SURFACE,
              edgecolor=GRID_COLOR, labelcolor='#F8FAFC')
    style_ax(ax, name, color)


# ── Main ────────────────────────────────────────────────────────────────────────
def main():
    print("Loading data...")
    device, full_x, train_pos, test_edges, test_labels = load_data()

    model_configs = [
        {"name": "FFN Baseline",         "class": FFNLinkPredictor,  "path": "src/models/ffn_best.pt",           "type": "ffn",       "in": full_x.size(1), "args": {}},
        {"name": "GCN",                  "class": GCNLinkPredictor,  "path": "src/models/gcn_best.pt",           "type": "gnn",       "in": full_x.size(1), "args": {}},
        {"name": "GraphSAGE",            "class": SAGELinkPredictor, "path": "src/models/graphsage_best.pt",     "type": "gnn",       "in": full_x.size(1), "args": {}},
        {"name": "GAT",                  "class": GATLinkPredictor,  "path": "src/models/gat_best.pt",           "type": "gnn",       "in": full_x.size(1), "args": {"heads": 4, "hidden_channels": 128}},
        {"name": "MultiTask GNN (Ours)", "class": MultiTaskGNN,      "path": "src/models/multitask_best.pt",     "type": "multitask", "in": 769,            "args": {}},
    ]

    roc_data = []   # (name, fpr, tpr, auc, color)

    for cfg in model_configs:
        args  = cfg["args"] if cfg["args"] else {"hidden_channels": 256}
        model = cfg["class"](in_channels=cfg["in"], **args).to(device)

        if not os.path.exists(cfg["path"]):
            print(f"  [SKIP] {cfg['name']} — weights not found")
            continue

        model.load_state_dict(torch.load(cfg["path"], map_location=device))
        scores = get_scores(model, cfg["type"], full_x, train_pos, test_edges)
        auc    = roc_auc_score(test_labels, scores)
        fpr, tpr, _ = roc_curve(test_labels, scores)
        color  = PALETTE[cfg["name"]]

        roc_data.append((cfg["name"], fpr, tpr, auc, color))
        print(f"  {cfg['name']:28s}  AUC = {auc:.4f}")

        # ── 1. Individual PNG per model ───────────────────────────────────────
        fig, ax = plt.subplots(figsize=(6, 5))
        fig.patch.set_facecolor(BG_DEEP)
        plot_single_roc(ax, fpr, tpr, auc, cfg["name"], color)
        ax.text(0.99, 0.01, "RSEARCH-AI",
                ha='right', va='bottom', fontsize=7.5,
                color='#475569', transform=ax.transAxes)
        plt.tight_layout(pad=1.5)
        fname = cfg["name"].lower().replace(" ", "_").replace("(", "").replace(")", "")
        out   = os.path.join(OUTPUT_DIR, f"roc_{fname}.png")
        plt.savefig(out, dpi=250, bbox_inches='tight', facecolor=fig.get_facecolor())
        plt.close()
        print(f"    → saved: {out}")


    # ── 2. Grid figure: 5 individual subplots + 1 combined ───────────────────
    fig = plt.figure(figsize=(18, 12))
    fig.patch.set_facecolor(BG_DEEP)
    fig.suptitle("ROC Curve Analysis — RSEARCH-GNN-RAG Models",
                 fontsize=18, fontweight='bold', color='#F8FAFC', y=0.98)

    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # Top row: first 3 individual plots
    for i, (name, fpr, tpr, auc, color) in enumerate(roc_data[:3]):
        ax = fig.add_subplot(gs[0, i])
        plot_single_roc(ax, fpr, tpr, auc, name, color)

    # Bottom-left: 4th individual
    ax4 = fig.add_subplot(gs[1, 0])
    name, fpr, tpr, auc, color = roc_data[3]
    plot_single_roc(ax4, fpr, tpr, auc, name, color)

    # Bottom-middle: 5th individual
    ax5 = fig.add_subplot(gs[1, 1])
    name, fpr, tpr, auc, color = roc_data[4]
    plot_single_roc(ax5, fpr, tpr, auc, name, color)

    # Bottom-right: COMBINED
    ax_comb = fig.add_subplot(gs[1, 2])
    ax_comb.set_facecolor(BG_SURFACE)
    ax_comb.plot([0, 1], [0, 1], color='#334155', lw=1, ls='--', alpha=0.6, label="Random")
    for name, fpr, tpr, auc, color in roc_data:
        ax_comb.fill_between(fpr, tpr, alpha=0.04, color=color)
        ax_comb.plot(fpr, tpr, color=color, lw=2,
                     label=f"{name.split('(')[0].strip()} ({auc:.3f})")
    ax_comb.set_title("All Models Combined", fontsize=12,
                       fontweight='bold', color='#F8FAFC', pad=10)
    ax_comb.set_xlabel("FPR", fontsize=10, color=MUTED_TEXT, labelpad=6)
    ax_comb.set_ylabel("TPR", fontsize=10, color=MUTED_TEXT, labelpad=6)
    ax_comb.tick_params(colors='#475569', labelsize=7)
    ax_comb.spines['top'].set_visible(False)
    ax_comb.spines['right'].set_visible(False)
    ax_comb.spines['bottom'].set_color(GRID_COLOR)
    ax_comb.spines['left'].set_color(GRID_COLOR)
    ax_comb.grid(True, alpha=0.06, color='#94A3B8')
    ax_comb.set_xlim([0, 1]); ax_comb.set_ylim([0, 1.02])
    ax_comb.legend(loc='lower right', fontsize=7.5,
                   framealpha=0.15, facecolor=BG_SURFACE,
                   edgecolor=GRID_COLOR, labelcolor='#F8FAFC')

    out_grid = os.path.join(OUTPUT_DIR, "roc_grid_all_models.png")
    plt.savefig(out_grid, dpi=250, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n  → Grid saved: {out_grid}")


    # ── 3. Standalone combined (large, publication quality) ──────────────────
    fig2, ax2 = plt.subplots(figsize=(9, 7))
    fig2.patch.set_facecolor(BG_DEEP)
    ax2.set_facecolor(BG_SURFACE)
    ax2.plot([0, 1], [0, 1], color='#475569', lw=1.2, ls='--',
             alpha=0.7, label="Random Classifier (AUC = 0.50)")

    for name, fpr, tpr, auc, color in roc_data:
        ax2.fill_between(fpr, tpr, alpha=0.05, color=color)
        ax2.plot(fpr, tpr, color=color, lw=2.5,
                 label=f"{name}  (AUC = {auc:.4f})")

    ax2.set_title("ROC Curve Comparison — All RSEARCH Models",
                  fontsize=15, fontweight='bold', color='#F8FAFC', pad=18)
    ax2.set_xlabel("False Positive Rate", fontsize=13, color=MUTED_TEXT, labelpad=10)
    ax2.set_ylabel("True Positive Rate",  fontsize=13, color=MUTED_TEXT, labelpad=10)
    ax2.tick_params(colors='#64748B')
    ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)
    ax2.spines['bottom'].set_color(GRID_COLOR); ax2.spines['left'].set_color(GRID_COLOR)
    ax2.grid(True, alpha=0.07, color='#94A3B8')
    ax2.set_xlim([0, 1]); ax2.set_ylim([0, 1.02])
    ax2.legend(loc='lower right', fontsize=11,
               framealpha=0.15, facecolor=BG_SURFACE,
               edgecolor=GRID_COLOR, labelcolor='#F8FAFC')
    ax2.text(0.99, 0.01, "RSEARCH-AI  •  Link Prediction Benchmark",
             ha='right', va='bottom', fontsize=8.5,
             color='#475569', transform=ax2.transAxes)

    out_combined = os.path.join(OUTPUT_DIR, "roc_combined_final.png")
    plt.tight_layout(pad=2)
    plt.savefig(out_combined, dpi=300, bbox_inches='tight', facecolor=fig2.get_facecolor())
    plt.close()
    print(f"  → Combined saved: {out_combined}")

    print(f"\n✅ All ROC plots saved to: ./{OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
