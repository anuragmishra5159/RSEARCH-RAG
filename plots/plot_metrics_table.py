"""
Metrics Table Generator — RSEARCH-GNN-RAG
Computes Accuracy, Precision, Recall, F1-Score, AUC for each model
and renders a high-quality PNG table.
"""
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score
)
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

    data           = load_and_split_data()
    full_x         = data['x'].to(device)
    train_pos      = data['train_pos'].to(device)
    test_pos       = data['test_pos'].to(device)
    test_neg       = data['test_neg'].to(device)
    test_edges     = torch.cat([test_pos, test_neg], dim=-1)
    test_labels    = torch.cat([
        torch.ones(test_pos.size(1)),
        torch.zeros(test_neg.size(1))
    ]).cpu().numpy()
    msg_edges = train_pos

    def get_scores(model, mtype):
        model.eval()
        with torch.no_grad():
            if mtype == "ffn":
                logits = model(full_x, test_edges).cpu()
            elif mtype == "multitask":
                xi = torch.cat([full_x[:, :768], full_x[:, 769:]], dim=1)
                logits, _ = model(xi, msg_edges, test_edges)
                logits = logits.cpu()
            else:
                logits = model(full_x, msg_edges, test_edges).cpu()
            return torch.sigmoid(logits).numpy()

    model_configs = [
        {"label": "FFN Baseline",         "class": FFNLinkPredictor,  "path": "src/models/ffn_best.pt",       "type": "ffn",       "in": full_x.size(1), "args": {}},
        {"label": "GCN",                  "class": GCNLinkPredictor,  "path": "src/models/gcn_best.pt",       "type": "gnn",       "in": full_x.size(1), "args": {}},
        {"label": "GraphSAGE",            "class": SAGELinkPredictor, "path": "src/models/graphsage_best.pt", "type": "gnn",       "in": full_x.size(1), "args": {}},
        {"label": "GAT",                  "class": GATLinkPredictor,  "path": "src/models/gat_best.pt",       "type": "gnn",       "in": full_x.size(1), "args": {"heads": 4, "hidden_channels": 128}},
        {"label": "MultiTask GNN (Ours)", "class": MultiTaskGNN,      "path": "src/models/multitask_best.pt", "type": "multitask", "in": 769,            "args": {}},
    ]

    rows = []  # (label, AUC, Acc, Prec, Recall, F1)
    for cfg in model_configs:
        args  = cfg["args"] if cfg["args"] else {"hidden_channels": 256}
        model = cfg["class"](in_channels=cfg["in"], **args).to(device)

        if not os.path.exists(cfg["path"]):
            print(f"  [SKIP] {cfg['label']} — weights not found")
            continue

        model.load_state_dict(torch.load(cfg["path"], map_location=device))
        scores = get_scores(model, cfg["type"])
        preds  = (scores > 0.5).astype(int)

        auc    = roc_auc_score(test_labels, scores)
        acc    = accuracy_score(test_labels, preds)
        prec   = precision_score(test_labels, preds, zero_division=0)
        rec    = recall_score(test_labels, preds, zero_division=0)
        f1     = f1_score(test_labels, preds, zero_division=0)

        rows.append((cfg["label"], auc, acc, prec, rec, f1))
        print(f"  {cfg['label']:28s} | AUC={auc:.4f} | Acc={acc:.4f} | "
              f"Prec={prec:.4f} | Rec={rec:.4f} | F1={f1:.4f}")

    # ── Render table ─────────────────────────────────────────────────────────
    COLS = ["Model", "AUC ↑", "Accuracy ↑", "Precision ↑", "Recall ↑", "F1-Score ↑"]
    COLORS_ROW = [
        "#10B981",  # emerald  FFN
        "#60A5FA",  # blue     GCN
        "#F59E0B",  # amber    GraphSAGE
        "#F87171",  # red      GAT
        "#A78BFA",  # violet   MultiTask
    ]

    cell_data = []
    row_colors = []
    for i, row in enumerate(rows):
        label, auc, acc, prec, rec, f1 = row
        # Mark best value in each column with ★
        cell_data.append([
            label,
            f"{auc:.4f}",
            f"{acc:.4f}",
            f"{prec:.4f}",
            f"{rec:.4f}",
            f"{f1:.4f}",
        ])
        row_colors.append([COLORS_ROW[i]] + ['#0f172a'] * 5)

    # Highlight the best value in each numeric column (cols 1-5)
    for col_idx in range(1, 6):
        col_vals = [float(cell_data[r][col_idx]) for r in range(len(cell_data))]
        best_row = int(np.argmax(col_vals))
        cell_data[best_row][col_idx] = f"★ {cell_data[best_row][col_idx]}"

    fig, ax = plt.subplots(figsize=(13, 4.2))
    fig.patch.set_facecolor('#030712')
    ax.set_facecolor('#030712')
    ax.axis('off')

    # Column widths (proportional)
    col_widths = [0.25, 0.13, 0.15, 0.16, 0.13, 0.15]

    table = ax.table(
        cellText=cell_data,
        colLabels=COLS,
        cellLoc='center',
        loc='center',
        colWidths=col_widths,
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.2)

    # Header styling
    for col in range(len(COLS)):
        hcell = table[0, col]
        hcell.set_facecolor('#1e293b')
        hcell.set_text_props(color='#F8FAFC', fontweight='bold', fontsize=11.5)
        hcell.set_edgecolor('#2563eb')
        hcell.set_linewidth(1.5)

    # Row styling
    for row_idx, row in enumerate(cell_data):
        accent = COLORS_ROW[row_idx]
        for col_idx in range(len(COLS)):
            cell = table[row_idx + 1, col_idx]
            if col_idx == 0:
                # Model name cell — accent left strip via facecolor
                cell.set_facecolor(accent + '28')   # semi-transparent accent
                cell.set_text_props(color=accent, fontweight='bold')
            else:
                cell.set_facecolor('#0f172a')
                txt = cell.get_text().get_text()
                if txt.startswith('★'):
                    cell.set_text_props(color='#FCD34D', fontweight='bold')  # gold star = best
                else:
                    cell.set_text_props(color='#CBD5E1')
            cell.set_edgecolor('#1e293b')
            cell.set_linewidth(0.8)

    ax.set_title(
        "RSEARCH-GNN-RAG  ·  Model Evaluation Metrics",
        fontsize=15, fontweight='bold',
        color='#F8FAFC', pad=18,
        x=0.5
    )
    ax.text(0.99, -0.05,
            "★ = Best result per metric   |   Test split: citation link prediction",
            ha='right', va='top',
            transform=ax.transAxes,
            fontsize=8.5, color='#475569')

    plt.tight_layout(pad=1.5)
    out = "metrics_table.png"
    plt.savefig(out, dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
    print(f"\n✅ Table saved → {out}")


if __name__ == "__main__":
    main()
