"""
CORA Dataset Benchmark — RSEARCH-GNN-RAG
=========================================
Runs the full 5-model comparison pipeline on the public CORA citation dataset.
Same architecture, same hard-negative mining strategy, same hyperparameters
as used on our custom Semantic Scholar dataset.

Usage:
    python cora_benchmark.py

Outputs:
    - cora_results.json     (all metrics)
    - cora_benchmark.txt    (full console log)
"""

import torch
import torch.nn as nn
import numpy as np
import json
import sys
import os
from datetime import datetime
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score, mean_squared_error
)
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import SAGEConv, GCNConv, GATConv

# ─── Config ───────────────────────────────────────────────────────────────────
EPOCHS       = 200
LR           = 0.001
WEIGHT_DECAY = 1e-4
HIDDEN       = 256
DROPOUT      = 0.3
ALPHA        = 1.0   # link loss weight
BETA         = 0.5   # regression loss weight
VAL_RATIO    = 0.10
TEST_RATIO   = 0.10
SEED         = 42

# Our custom dataset results (from paper) — for side-by-side comparison
OUR_RESULTS = {
    "FFN":         {"AUC": 0.9488, "Acc": 0.7996, "Prec": 0.7953, "Rec": 0.8055, "F1": 0.8004},
    "GCN":         {"AUC": 0.8874, "Acc": 0.8015, "Prec": 0.7869, "Rec": 0.8306, "F1": 0.8082},
    "GraphSAGE":   {"AUC": 0.9074, "Acc": 0.8361, "Prec": 0.8249, "Rec": 0.8496, "F1": 0.8371},
    "GAT":         {"AUC": 0.7926, "Acc": 0.5592, "Prec": 0.5317, "Rec": 0.9926, "F1": 0.6929},
    "MultiTask":   {"AUC": 0.9096, "Acc": 0.8352, "Prec": 0.8407, "Rec": 0.8270, "F1": 0.8338,
                    "MSE_before": 23.75, "MSE_after": 4.96},
}

torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ─── 1.  LOAD CORA ────────────────────────────────────────────────────────────
def load_cora():
    print("=" * 60)
    print("  Loading CORA dataset...")
    print("=" * 60)
    dataset = Planetoid(root='./data/CORA', name='Cora')
    data    = dataset[0]

    num_nodes   = data.num_nodes
    num_edges   = data.edge_index.size(1)
    num_feats   = data.num_node_features
    in_degrees  = torch.zeros(num_nodes, dtype=torch.float)
    for dst in data.edge_index[1]:
        in_degrees[dst] += 1
    avg_degree = in_degrees.mean().item()

    print(f"  Nodes            : {num_nodes}")
    print(f"  Edges            : {num_edges}")
    print(f"  Node features    : {num_feats}-dim  (Bag-of-Words)")
    print(f"  Classes          : {dataset.num_classes}")
    print(f"  Avg in-degree    : {avg_degree:.2f}  (used as regression target proxy)")
    print(f"  Device           : {device}")
    print()
    return data, in_degrees


# ─── 2.  HARD-NEGATIVE MINING ─────────────────────────────────────────────────
def mine_hard_negatives(num_samples, num_nodes, pos_edge_set, features):
    """Same strategy as dataset.py: find high-cosine-similarity non-edges."""
    feats = features.float()
    norms = torch.norm(feats, dim=1, keepdim=True).clamp(min=1e-8)
    feats = feats / norms

    neg_edges, tries, max_tries = [], 0, num_samples * 15
    while len(neg_edges) < num_samples and tries < max_tries:
        tries += 1
        u = int(np.random.randint(0, num_nodes))
        sims = torch.mv(feats, feats[u])
        # top-50 most similar
        k = min(50, num_nodes)
        top_vals, top_idx = torch.topk(sims, k)
        for v_t in top_idx[1:]:                      # skip self
            v = int(v_t.item())
            if (u, v) not in pos_edge_set:
                neg_edges.append((u, v))
                pos_edge_set.add((u, v))
                break
        else:
            # fallback random
            v = int(np.random.randint(0, num_nodes))
            if u != v and (u, v) not in pos_edge_set:
                neg_edges.append((u, v))
                pos_edge_set.add((u, v))

    return np.array(neg_edges, dtype=np.int64)


def build_splits(data):
    all_edges = data.edge_index.t().numpy()   # (E, 2)
    num_edges = len(all_edges)
    idx       = np.random.permutation(num_edges)

    n_test  = int(num_edges * TEST_RATIO)
    n_val   = int(num_edges * VAL_RATIO)
    n_train = num_edges - n_test - n_val

    train_edges = all_edges[idx[:n_train]]
    val_edges   = all_edges[idx[n_train:n_train + n_val]]
    test_edges  = all_edges[idx[n_train + n_val:]]

    pos_set = set(map(tuple, all_edges))

    print(f"  Split sizes  → train={len(train_edges)} | val={len(val_edges)} | test={len(test_edges)}")
    print("  Mining hard negatives (high cosine-sim, no edge)...")

    neg_train = mine_hard_negatives(len(train_edges), data.num_nodes, pos_set, data.x)
    neg_val   = mine_hard_negatives(len(val_edges),   data.num_nodes, pos_set, data.x)
    neg_test  = mine_hard_negatives(len(test_edges),  data.num_nodes, pos_set, data.x)

    print(f"  Negatives    → train={len(neg_train)} | val={len(neg_val)} | test={len(neg_test)}")
    print()

    def t(arr): return torch.tensor(arr.T, dtype=torch.long)

    return {
        'train_pos': t(train_edges), 'train_neg': t(neg_train),
        'val_pos':   t(val_edges),   'val_neg':   t(neg_val),
        'test_pos':  t(test_edges),  'test_neg':  t(neg_test),
    }


# ─── 3.  MODEL DEFINITIONS ────────────────────────────────────────────────────

class FFN(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels * 2, HIDDEN),
            nn.BatchNorm1d(HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, HIDDEN // 2),
            nn.BatchNorm1d(HIDDEN // 2), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN // 2, 1)
        )
    def forward(self, x, msg_ei, pred_ei):
        src = x[pred_ei[0]]; dst = x[pred_ei[1]]
        return self.mlp(torch.cat([src, dst], dim=-1)).squeeze(-1)


class GCN(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.c1   = GCNConv(in_channels, HIDDEN)
        self.c2   = GCNConv(HIDDEN, HIDDEN)
        self.drop = nn.Dropout(DROPOUT)
        self.mlp  = nn.Sequential(
            nn.Linear(HIDDEN * 2, HIDDEN),
            nn.BatchNorm1d(HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, HIDDEN // 2),
            nn.BatchNorm1d(HIDDEN // 2), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN // 2, 1)
        )
    def encode(self, x, ei):
        x = torch.relu(self.c1(x, ei)); x = self.drop(x)
        return self.c2(x, ei)
    def forward(self, x, msg_ei, pred_ei):
        z = self.encode(x, msg_ei)
        return self.mlp(torch.cat([z[pred_ei[0]], z[pred_ei[1]]], dim=-1)).squeeze(-1)


class GraphSAGENet(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.c1   = SAGEConv(in_channels, HIDDEN)
        self.c2   = SAGEConv(HIDDEN, HIDDEN)
        self.drop = nn.Dropout(DROPOUT)
        self.mlp  = nn.Sequential(
            nn.Linear(HIDDEN * 2, HIDDEN),
            nn.BatchNorm1d(HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, HIDDEN // 2),
            nn.BatchNorm1d(HIDDEN // 2), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN // 2, 1)
        )
    def encode(self, x, ei):
        x = torch.relu(self.c1(x, ei)); x = self.drop(x)
        return self.c2(x, ei)
    def forward(self, x, msg_ei, pred_ei):
        z = self.encode(x, msg_ei)
        return self.mlp(torch.cat([z[pred_ei[0]], z[pred_ei[1]]], dim=-1)).squeeze(-1)


class GATNet(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        heads = 4
        self.c1   = GATConv(in_channels, HIDDEN // heads, heads=heads, dropout=DROPOUT)
        self.c2   = GATConv(HIDDEN, HIDDEN // heads, heads=heads, dropout=DROPOUT)
        self.drop = nn.Dropout(DROPOUT)
        self.mlp  = nn.Sequential(
            nn.Linear(HIDDEN * 2, HIDDEN),
            nn.BatchNorm1d(HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, HIDDEN // 2),
            nn.BatchNorm1d(HIDDEN // 2), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN // 2, 1)
        )
    def encode(self, x, ei):
        x = torch.relu(self.c1(x, ei)); x = self.drop(x)
        return self.c2(x, ei)
    def forward(self, x, msg_ei, pred_ei):
        z = self.encode(x, msg_ei)
        return self.mlp(torch.cat([z[pred_ei[0]], z[pred_ei[1]]], dim=-1)).squeeze(-1)


class MultiTaskGNN(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.c1   = SAGEConv(in_channels, HIDDEN)
        self.c2   = SAGEConv(HIDDEN, HIDDEN)
        self.norm = nn.LayerNorm(HIDDEN)
        self.drop = nn.Dropout(DROPOUT)
        fused     = in_channels + HIDDEN

        self.link_head = nn.Sequential(
            nn.Linear(fused * 2, HIDDEN),
            nn.BatchNorm1d(HIDDEN), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN, HIDDEN // 2),
            nn.BatchNorm1d(HIDDEN // 2), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN // 2, 1)
        )
        self.reg_head = nn.Sequential(
            nn.Linear(fused, HIDDEN // 2),
            nn.BatchNorm1d(HIDDEN // 2), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN // 2, 1)
        )

    def encode(self, x, ei):
        z1 = torch.relu(self.c1(x, ei)); z1 = self.drop(z1)
        z2 = torch.relu(self.c2(z1, ei)); z2 = self.drop(z2)
        z  = self.norm(z1 + z2)           # residual
        return torch.cat([x, z], dim=-1)  # skip connection

    def forward(self, x, msg_ei, pred_ei):
        fz = self.encode(x, msg_ei)
        link_logits = self.link_head(
            torch.cat([fz[pred_ei[0]], fz[pred_ei[1]]], dim=-1)
        ).squeeze(-1)
        node_preds = self.reg_head(fz).squeeze(-1)
        return link_logits, node_preds


# ─── 4.  TRAINING HELPERS ─────────────────────────────────────────────────────

def get_labels(pos, neg, dev):
    edges  = torch.cat([pos, neg], dim=-1).to(dev)
    labels = torch.cat([torch.ones(pos.size(1)), torch.zeros(neg.size(1))]).to(dev)
    return edges, labels


def compute_link_metrics(logits, labels):
    probs = torch.sigmoid(logits).cpu().numpy()
    y     = labels.cpu().numpy().astype(int)
    preds = (probs > 0.5).astype(int)
    return {
        "AUC":  round(float(roc_auc_score(y, probs)), 4),
        "Acc":  round(float(accuracy_score(y, preds)), 4),
        "Prec": round(float(precision_score(y, preds, zero_division=0)), 4),
        "Rec":  round(float(recall_score(y, preds, zero_division=0)), 4),
        "F1":   round(float(f1_score(y, preds, zero_division=0)), 4),
    }


# ─── 5.  TRAIN SINGLE-TASK MODEL ──────────────────────────────────────────────

def train_single(name, model, x, splits, dev):
    print(f"  Training {name} ...")
    model = model.to(dev)
    x     = x.to(dev)
    opt   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    bce   = nn.BCEWithLogitsLoss()

    msg_ei    = splits['train_pos'].to(dev)
    best_auc  = 0
    best_state= None

    for ep in range(1, EPOCHS + 1):
        model.train(); opt.zero_grad()
        tr_ei, tr_lab = get_labels(splits['train_pos'], splits['train_neg'], dev)
        logits = model(x, msg_ei, tr_ei)
        loss   = bce(logits, tr_lab)
        loss.backward(); opt.step()

        if ep % 20 == 0:
            model.eval()
            with torch.no_grad():
                v_ei, v_lab = get_labels(splits['val_pos'], splits['val_neg'], dev)
                v_log = model(x, msg_ei, v_ei)
                m     = compute_link_metrics(v_log, v_lab)
                if m['AUC'] > best_auc:
                    best_auc   = m['AUC']
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            model.train()

    # Test
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        t_ei, t_lab = get_labels(splits['test_pos'], splits['test_neg'], dev)
        t_log = model(x, msg_ei, t_ei)
        metrics = compute_link_metrics(t_log, t_lab)

    print(f"    AUC={metrics['AUC']}  Acc={metrics['Acc']}  "
          f"Prec={metrics['Prec']}  Rec={metrics['Rec']}  F1={metrics['F1']}")
    return metrics


# ─── 6.  TRAIN MULTI-TASK MODEL ───────────────────────────────────────────────

def train_multitask(model, x, reg_target, splits, dev):
    print("  Training MultiTask GNN ...")
    model  = model.to(dev)
    x      = x.to(dev)
    target = reg_target.to(dev)
    opt    = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    bce    = nn.BCEWithLogitsLoss()
    mse    = nn.MSELoss()

    msg_ei    = splits['train_pos'].to(dev)
    best_auc  = 0
    best_state= None
    mse_init  = None
    mse_final = None

    for ep in range(1, EPOCHS + 1):
        model.train(); opt.zero_grad()
        tr_ei, tr_lab = get_labels(splits['train_pos'], splits['train_neg'], dev)
        link_log, node_pred = model(x, msg_ei, tr_ei)
        loss_link = bce(link_log, tr_lab)
        loss_reg  = mse(node_pred, target)
        if mse_init is None:
            mse_init = loss_reg.item()
        loss = ALPHA * loss_link + BETA * loss_reg
        loss.backward(); opt.step()

        if ep % 20 == 0:
            model.eval()
            with torch.no_grad():
                v_ei, v_lab = get_labels(splits['val_pos'], splits['val_neg'], dev)
                v_log, _    = model(x, msg_ei, v_ei)
                m = compute_link_metrics(v_log, v_lab)
                if m['AUC'] > best_auc:
                    best_auc   = m['AUC']
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            model.train()

    # Test
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        t_ei, t_lab = get_labels(splits['test_pos'], splits['test_neg'], dev)
        t_log, t_node = model(x, msg_ei, t_ei)
        link_metrics = compute_link_metrics(t_log, t_lab)
        mse_final = float(mean_squared_error(
            target.cpu().numpy(), t_node.cpu().numpy()
        ))

    link_metrics['MSE_before'] = round(mse_init, 4)
    link_metrics['MSE_after']  = round(mse_final, 4)
    print(f"    AUC={link_metrics['AUC']}  Acc={link_metrics['Acc']}  "
          f"Prec={link_metrics['Prec']}  Rec={link_metrics['Rec']}  F1={link_metrics['F1']}")
    print(f"    Regression MSE  before={mse_init:.4f}  after={mse_final:.4f}")
    return link_metrics


# ─── 7.  PRINT COMPARISON TABLE ───────────────────────────────────────────────

def print_comparison(cora_res):
    models = ["FFN", "GCN", "GraphSAGE", "GAT", "MultiTask"]
    metrics = ["AUC", "Acc", "Prec", "Rec", "F1"]

    def hdr(s, w): return s.center(w)
    def val(v, w): return f"{v:.4f}".center(w)

    COL = 8
    print()
    print("=" * 90)
    print("  RESULTS COMPARISON:  Our Dataset (Semantic Scholar) vs. CORA Benchmark")
    print("=" * 90)
    print(f"{'Model':<12} {'Metric':<7}", end="")
    print(f"{'Our Dataset':^{COL*2+3}}", end="")
    print(f"{'CORA':^{COL*2+3}}")
    print(f"{'':<12} {'':<7}", end="")
    print(f"{'(Sem. Scholar, 1598 nodes)':^{COL*2+3}}", end="")
    print(f"{'(2708 nodes, BoW feats)':^{COL*2+3}}")
    print("-" * 90)

    for model in models:
        our = OUR_RESULTS[model]
        cor = cora_res.get(model, {})
        first = True
        for met in metrics:
            label = model if first else ""
            ov = our.get(met, 0.0)
            cv = cor.get(met, 0.0)
            diff = cv - ov
            arrow = "▲" if diff > 0 else ("▼" if diff < 0 else "=")
            print(f"  {label:<10} {met:<7} {ov:>8.4f}          {cv:>8.4f}   {arrow} {abs(diff):.4f}")
            first = False
        if model == "MultiTask":
            print(f"  {'':10} {'MSE_b':<7} {our.get('MSE_before',0):>8.4f}          {cor.get('MSE_before',0):>8.4f}")
            print(f"  {'':10} {'MSE_a':<7} {our.get('MSE_after',0):>8.4f}          {cor.get('MSE_after',0):>8.4f}")
        print()

    print("=" * 90)
    print("  Legend: ▲ = CORA higher | ▼ = CORA lower | = same")
    print("=" * 90)


# ─── 8.  MAIN ─────────────────────────────────────────────────────────────────

def main():
    log_lines = []

    class Tee:
        def __init__(self, *streams):
            self.streams = streams
        def write(self, msg):
            for s in self.streams:
                s.write(msg)
        def flush(self):
            for s in self.streams:
                s.flush()

    log_file = open("cora_benchmark.txt", "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, log_file)

    print(f"\n  CORA Benchmark Run — {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Device: {device} | Epochs: {EPOCHS} | Seed: {SEED}\n")

    # Load dataset
    data, in_degrees = load_cora()

    # Features: CORA BoW (1433-dim)
    x = data.x.float()

    # Regression target: normalized in-degree (proxy for citation count)
    reg_target = in_degrees
    reg_target = (reg_target - reg_target.min()) / (reg_target.max() - reg_target.min() + 1e-8)

    in_channels = x.size(1)
    print(f"  Input feature dim : {in_channels}")
    print(f"  Regression target : normalized in-degree (min=0, max=1)\n")

    # Build splits
    print("  Building train/val/test splits with hard-negative mining...")
    splits = build_splits(data)

    cora_results = {}

    # Train all 5 models
    print("\n" + "─" * 60)
    print("  [1/5] FFN (no graph)")
    print("─" * 60)
    cora_results["FFN"] = train_single("FFN", FFN(in_channels), x, splits, device)

    print("\n" + "─" * 60)
    print("  [2/5] GCN")
    print("─" * 60)
    cora_results["GCN"] = train_single("GCN", GCN(in_channels), x, splits, device)

    print("\n" + "─" * 60)
    print("  [3/5] GraphSAGE")
    print("─" * 60)
    cora_results["GraphSAGE"] = train_single("GraphSAGE", GraphSAGENet(in_channels), x, splits, device)

    print("\n" + "─" * 60)
    print("  [4/5] GAT")
    print("─" * 60)
    cora_results["GAT"] = train_single("GAT", GATNet(in_channels), x, splits, device)

    print("\n" + "─" * 60)
    print("  [5/5] Multi-Task Fusion GNN (proposed)")
    print("─" * 60)
    cora_results["MultiTask"] = train_multitask(
        MultiTaskGNN(in_channels), x, reg_target, splits, device
    )

    # Print comparison
    print_comparison(cora_results)

    # Save JSON
    out = {
        "run_info": {
            "timestamp": datetime.now().isoformat(),
            "device": str(device),
            "epochs": EPOCHS,
            "seed": SEED,
            "dataset": "CORA (Planetoid)",
            "nodes": int(data.num_nodes),
            "edges": int(data.edge_index.size(1)),
            "feature_dim": int(in_channels),
            "regression_target": "normalized in-degree"
        },
        "cora_results":    cora_results,
        "our_results":     OUR_RESULTS,
    }
    with open("cora_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\n  Results saved → cora_results.json")
    print("  Console log   → cora_benchmark.txt\n")

    sys.stdout = sys.__stdout__
    log_file.close()


if __name__ == "__main__":
    main()
