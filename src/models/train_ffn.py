"""
FFN Model Training Script — RSEARCH-GNN-RAG
Trains and evaluates the Baseline Feed-Forward Network.
"""
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score
from src.models.ffn import FFNLinkPredictor
from src.models.dataset import load_and_split_data

EPOCHS = 40
LR = 0.001
WEIGHT_DECAY = 1e-4

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Training FFN Baseline on: {device}")

    # 1. Load data
    data = load_and_split_data()
    x = data['x'].to(device)
    in_channels = x.size(1)

    # 2. Init Model
    model = FFNLinkPredictor(in_channels=in_channels, hidden_channels=256).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss()

    # Move edges to device
    train_pos = data['train_pos'].to(device)
    train_neg = data['train_neg'].to(device)
    val_pos = data['val_pos'].to(device)
    val_neg = data['val_neg'].to(device)
    test_pos = data['test_pos'].to(device)
    test_neg = data['test_neg'].to(device)

    best_val_auc = 0
    best_epoch = 0

    print("\nStarting Training...")
    print(f"{'Epoch':>5} | {'Loss':>8} | {'Val AUC':>8} | {'Val AP':>8}")
    print("-" * 40)

    for epoch in range(1, EPOCHS + 1):
        # ---------- TRAIN ----------
        model.train()
        optimizer.zero_grad()

        # Concatenate positive and negative edges
        edge_label_index = torch.cat([train_pos, train_neg], dim=-1)
        # Create labels: 1 for pos, 0 for neg
        labels = torch.cat([torch.ones(train_pos.size(1)), torch.zeros(train_neg.size(1))]).to(device)

        # Forward pass
        logits = model(x, edge_label_index)
        loss = criterion(logits, labels)
        
        loss.backward()
        optimizer.step()

        # ---------- VALIDATION ----------
        if epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                val_edges = torch.cat([val_pos, val_neg], dim=-1)
                val_labels = torch.cat([torch.ones(val_pos.size(1)), torch.zeros(val_neg.size(1))]).cpu()
                val_logits = model(x, val_edges).cpu()
                val_preds = torch.sigmoid(val_logits).numpy()

                val_auc = roc_auc_score(val_labels.numpy(), val_preds)
                val_ap = average_precision_score(val_labels.numpy(), val_preds)

                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    best_epoch = epoch
                    # Save best model
                    torch.save(model.state_dict(), "src/models/ffn_best.pt")

                print(f"{epoch:5d} | {loss.item():8.4f} | {val_auc:8.4f} | {val_ap:8.4f}")

    print("-" * 40)
    print(f"✅ Training Complete. Best Val AUC: {best_val_auc:.4f} at Epoch {best_epoch}\n")

    # ---------- TESTING ----------
    print("🧪 Running Baseline FFN on Test Set...")
    model.load_state_dict(torch.load("src/models/ffn_best.pt"))
    model.eval()
    with torch.no_grad():
        test_edges = torch.cat([test_pos, test_neg], dim=-1)
        test_labels = torch.cat([torch.ones(test_pos.size(1)), torch.zeros(test_neg.size(1))]).cpu()
        test_logits = model(x, test_edges).cpu()
        test_preds = torch.sigmoid(test_logits).numpy()

        test_auc = roc_auc_score(test_labels.numpy(), test_preds)
        test_ap = average_precision_score(test_labels.numpy(), test_preds)

        # Basic precision @ threshold 0.5
        threshold_preds = (test_preds > 0.5).astype(int)
        accuracy = (threshold_preds == test_labels.numpy()).mean()

    print("📊 Baseline FFN Test Results:")
    print("=" * 30)
    print(f"  Test AUC : {test_auc:.4f}")
    print(f"  Test AP  : {test_ap:.4f}")
    print(f"  Test Acc : {accuracy:.4f}")
    print("=" * 30)


if __name__ == "__main__":
    train()
