"""
ROC Curve Comparison for All RSEARCH-GNN-RAG Models
Plots the actual ROC curve for each model side-by-side.
"""
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
import os

from src.models.gcn import GCNLinkPredictor
from src.models.graphsage import SAGELinkPredictor
from src.models.gat import GATLinkPredictor
from src.models.ffn import FFNLinkPredictor
from src.models.multitask_gnn import MultiTaskGNN
from src.models.dataset import load_and_split_data

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running on: {device}")

    # Load data
    data = load_and_split_data()
    full_x     = data['x'].to(device)
    train_pos  = data['train_pos'].to(device)
    test_pos   = data['test_pos'].to(device)
    test_neg   = data['test_neg'].to(device)
    
    test_edges = torch.cat([test_pos, test_neg], dim=-1)
    test_labels = torch.cat([
        torch.ones(test_pos.size(1)),
        torch.zeros(test_neg.size(1))
    ]).cpu().numpy()

    message_edge_index = train_pos

    def get_scores(model, model_type):
        model.eval()
        with torch.no_grad():
            if model_type == "ffn":
                logits = model(full_x, test_edges).cpu()
            elif model_type == "multitask":
                x_input = torch.cat([full_x[:, :768], full_x[:, 769:]], dim=1)
                logits, _ = model(x_input, message_edge_index, test_edges)
                logits = logits.cpu()
            else:
                logits = model(full_x, message_edge_index, test_edges).cpu()
            return torch.sigmoid(logits).numpy()

    model_configs = [
        {"name": "FFN Baseline",   "class": FFNLinkPredictor,  "path": "src/models/ffn_best.pt",       "type": "ffn",       "in": full_x.size(1), "args": {}},
        {"name": "GCN",            "class": GCNLinkPredictor,  "path": "src/models/gcn_best.pt",       "type": "gnn",       "in": full_x.size(1), "args": {}},
        {"name": "GraphSAGE",      "class": SAGELinkPredictor, "path": "src/models/graphsage_best.pt", "type": "gnn",       "in": full_x.size(1), "args": {}},
        {"name": "GAT",            "class": GATLinkPredictor,  "path": "src/models/gat_best.pt",       "type": "gnn",       "in": full_x.size(1), "args": {"heads": 4, "hidden_channels": 128}},
        {"name": "MultiTask GNN (Ours)", "class": MultiTaskGNN,"path": "src/models/multitask_best.pt","type": "multitask", "in": 769,            "args": {}},
    ]

    # Color palette: high contrast, distinct
    COLORS = [
        "#10B981",  # emerald  - FFN
        "#60A5FA",  # blue     - GCN
        "#F59E0B",  # amber    - GraphSAGE
        "#F87171",  # red      - GAT
        "#A78BFA",  # violet   - MultiTask (ours)
    ]

    # ── Plot ──────────────────────────────────────────────────────────────────
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(9, 7))
    fig.patch.set_facecolor('#030712')
    ax.set_facecolor('#0f172a')

    for cfg, color in zip(model_configs, COLORS):
        args = cfg["args"] if cfg["args"] else {"hidden_channels": 256}
        model = cfg["class"](in_channels=cfg["in"], **args).to(device)
        
        if not os.path.exists(cfg["path"]):
            print(f"  [SKIP] Weights not found: {cfg['path']}")
            continue

        model.load_state_dict(torch.load(cfg["path"], map_location=device))
        scores = get_scores(model, cfg["type"])
        auc    = roc_auc_score(test_labels, scores)
        fpr, tpr, _ = roc_curve(test_labels, scores)

        ax.plot(fpr, tpr,
                color=color,
                linewidth=2.5,
                label=f"{cfg['name']}  (AUC = {auc:.4f})")
        
        # Fill under the curve very lightly
        ax.fill_between(fpr, tpr, alpha=0.04, color=color)
        print(f"  {cfg['name']:28s} | AUC = {auc:.4f}")

    # Diagonal baseline
    ax.plot([0, 1], [0, 1],
            color='#475569', linewidth=1.2, linestyle='--', alpha=0.7,
            label="Random Classifier (AUC = 0.50)")

    # Styling
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=13, color='#94A3B8', labelpad=10)
    ax.set_ylabel("True Positive Rate",  fontsize=13, color='#94A3B8', labelpad=10)
    ax.set_title("ROC Curve Comparison — RSEARCH-GNN-RAG Models",
                 fontsize=15, fontweight='bold', color='#F8FAFC', pad=18)
    ax.tick_params(colors='#64748B')
    ax.spines['bottom'].set_color('#1e293b')
    ax.spines['left'].set_color('#1e293b')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.07, color='#94A3B8')

    legend = ax.legend(
        loc='lower right',
        fontsize=11,
        framealpha=0.15,
        facecolor='#0f172a',
        edgecolor='#1e293b',
        labelcolor='#F8FAFC'
    )

    # Watermark
    ax.text(0.99, 0.01, "RSEARCH-AI  •  Link Prediction Benchmark",
            ha='right', va='bottom', fontsize=8.5,
            color='#475569', transform=ax.transAxes)

    plt.tight_layout(pad=2.0)
    out = "roc_comparison.png"
    plt.savefig(out, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
    print(f"\n✅ ROC curve saved → {out}")

if __name__ == "__main__":
    main()
