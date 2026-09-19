"""
Multi-Task GNN Training Script — RSEARCH-GNN-RAG
Trains Link Prediction and Node Regression simultaneously with a combined loss function.
"""
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score, mean_squared_error, r2_score
from src.models.dataset import load_and_split_data
from src.models.multitask_gnn import MultiTaskGNN

EPOCHS = 75
LR = 0.001
WEIGHT_DECAY = 1e-4

# Weighting factors to balance the Multi-Task Loss
ALPHA = 1.0  # Link Prediction weight
BETA = 0.1   # Node Regression weight (light regularizer, not a competing loss)


def train_multitask():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🚀 Training Multi-Task GNN on: {device}")

    # 1. Load data
    data = load_and_split_data()
    full_x = data['x'].to(device)

    # 🚨 CRITICAL: We cannot pass the actual target feature into the model as an input!
    # Our data matrix `X` = [768-dim SciBERT, 1-dim Citation_Count, 1-dim Year]
    # We must strip out the Target (Citation_Count at index 768)
    
    # Extract Target (norm_citations)
    target_citations = full_x[:, 768]
    
    # Input X = SciBERT + Year (indices 0..767, and 769)
    # We remove index 768
    x_input = torch.cat([full_x[:, :768], full_x[:, 769:]], dim=1)
    in_channels = x_input.size(1)

    print(f"✅ Stripped Target from X. Input features shape: {x_input.shape}")

    # Move edges to device
    train_pos = data['train_pos'].to(device)
    train_neg = data['train_neg'].to(device)
    val_pos = data['val_pos'].to(device)
    val_neg = data['val_neg'].to(device)
    test_pos = data['test_pos'].to(device)
    test_neg = data['test_neg'].to(device)

    message_edge_index = train_pos

    # 2. Init Model
    model = MultiTaskGNN(in_channels=in_channels, hidden_channels=256).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    
    # Separate loss functions for the two tasks
    criterion_link = nn.BCEWithLogitsLoss()
    criterion_reg = nn.MSELoss()

    best_val_auc = 0
    best_epoch = 0
    save_path = "src/models/multitask_best.pt"

    print("\nStarting Multi-Task Training...")
    print(f"{'Epoch':>5} | {'Tot Loss':>8} | {'L-Loss':>6} | {'R-Loss':>6} | {'Val AUC':>8} | {'Val R2':>8}")
    print("-" * 65)

    for epoch in range(1, EPOCHS + 1):
        # ---------- TRAIN ----------
        model.train()
        optimizer.zero_grad()

        # Link Pred targets
        predict_edge_index = torch.cat([train_pos, train_neg], dim=-1)
        link_labels = torch.cat([torch.ones(train_pos.size(1)), torch.zeros(train_neg.size(1))]).to(device)

        # Forward
        link_logits, node_preds = model(x_input, message_edge_index, predict_edge_index)
        
        # Calculate individual losses
        loss_link = criterion_link(link_logits, link_labels)
        loss_reg = criterion_reg(node_preds, target_citations)
        
        # Combine losses
        loss = (ALPHA * loss_link) + (BETA * loss_reg)
        
        loss.backward()
        optimizer.step()

        # ---------- VALIDATION ----------
        if epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                val_edges = torch.cat([val_pos, val_neg], dim=-1)
                val_labels = torch.cat([torch.ones(val_pos.size(1)), torch.zeros(val_neg.size(1))]).cpu()
                
                val_link_logits, val_node_preds = model(x_input, message_edge_index, val_edges)
                val_link_logits = val_link_logits.cpu()
                val_node_preds = val_node_preds.cpu()
                
                # Metrics Task 1 (Classification)
                val_preds = torch.sigmoid(val_link_logits).numpy()
                val_auc = roc_auc_score(val_labels.numpy(), val_preds)
                
                # Metrics Task 2 (Regression)
                val_r2 = r2_score(target_citations.cpu().numpy(), val_node_preds.numpy())

                # Save on best link prediction capability (or a blended metric)
                if val_auc > best_val_auc:
                    best_val_auc = val_auc
                    best_epoch = epoch
                    torch.save(model.state_dict(), save_path)

                print(f"{epoch:5d} | {loss.item():8.4f} | {loss_link.item():6.4f} | {loss_reg.item():6.4f} | {val_auc:8.4f} | {val_r2:8.4f}")

    print("-" * 65)
    print(f"✅ Training Complete. Best Val AUC: {best_val_auc:.4f} at Epoch {best_epoch}\n")

    # ---------- TESTING ----------
    print("🧪 Running MultiTaskGNN on Test Set...")
    model.load_state_dict(torch.load(save_path))
    model.eval()
    with torch.no_grad():
        test_edges = torch.cat([test_pos, test_neg], dim=-1)
        test_labels = torch.cat([torch.ones(test_pos.size(1)), torch.zeros(test_neg.size(1))]).cpu()
        
        test_link_logits, test_node_preds = model(x_input, message_edge_index, test_edges)
        test_link_logits = test_link_logits.cpu()
        test_node_preds = test_node_preds.cpu()

        # Task 1 Test
        test_preds = torch.sigmoid(test_link_logits).numpy()
        test_auc = roc_auc_score(test_labels.numpy(), test_preds)
        test_ap = average_precision_score(test_labels.numpy(), test_preds)
        threshold_preds = (test_preds > 0.5).astype(int)
        accuracy = (threshold_preds == test_labels.numpy()).mean()

        # Task 2 Test
        test_mse = mean_squared_error(target_citations.cpu().numpy(), test_node_preds.numpy())
        test_r2 = r2_score(target_citations.cpu().numpy(), test_node_preds.numpy())

    print("📊 Multi-Task GNN Test Results:")
    print("=" * 40)
    print(f"  [Task 1: Link Prediction]")
    print(f"    Test AUC : {test_auc:.4f}")
    print(f"    Test AP  : {test_ap:.4f}")
    print(f"    Test Acc : {accuracy:.4f}")
    print(f"  [Task 2: Node Regression]")
    print(f"    Test MSE : {test_mse:.4f}")
    print(f"    Test R^2 : {test_r2:.4f}")
    print("=" * 40)


if __name__ == "__main__":
    train_multitask()
