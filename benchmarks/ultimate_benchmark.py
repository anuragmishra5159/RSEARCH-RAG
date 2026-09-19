import torch
import torch.nn as nn
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, average_precision_score

# Import architectures
from src.models.gcn import GCNLinkPredictor
from src.models.graphsage import SAGELinkPredictor
from src.models.gat import GATLinkPredictor
from src.models.ffn import FFNLinkPredictor
from src.models.multitask_gnn import MultiTaskGNN
from src.models.dataset import load_and_split_data

def benchmark_all():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Benchmarking models on: {device}")

    # 1. Load Data
    data = load_and_split_data()
    full_x = data['x'].to(device)
    
    # Edges
    train_pos = data['train_pos'].to(device)
    test_pos = data['test_pos'].to(device)
    test_neg = data['test_neg'].to(device)
    
    test_edges = torch.cat([test_pos, test_neg], dim=-1)
    test_labels = torch.cat([torch.ones(test_pos.size(1)), torch.zeros(test_neg.size(1))]).cpu().numpy()
    
    message_edge_index = train_pos
    
    # 2. Results Container
    results = {
        "AUC": [],
        "Accuracy": [],
        "Models": ["FFN (Baseline)", "GCN", "GraphSAGE", "GAT", "MultiTask GNN (Ours)"]
    }
    
    raw_results = {}

    # Helper for evaluation
    def evaluate(model, model_type="gnn"):
        model.eval()
        with torch.no_grad():
            if model_type == "ffn":
                logits = model(full_x, test_edges).cpu()
            elif model_type == "multitask":
                # MultiTask specific input stripping
                x_input = torch.cat([full_x[:, :768], full_x[:, 769:]], dim=1)
                logits, _ = model(x_input, message_edge_index, test_edges)
                logits = logits.cpu()
            else:
                logits = model(full_x, message_edge_index, test_edges).cpu()
            
            preds = torch.sigmoid(logits).numpy()
            auc = roc_auc_score(test_labels, preds)
            acc = ((preds > 0.5).astype(int) == test_labels).mean()
            return auc, acc

    # 3. Model Instances
    model_configs = [
        {"name": "FFN", "class": FFNLinkPredictor, "path": "src/models/ffn_best.pt", "type": "ffn", "in": full_x.size(1)},
        {"name": "GCN", "class": GCNLinkPredictor, "path": "src/models/gcn_best.pt", "type": "gnn", "in": full_x.size(1)},
        {"name": "GraphSAGE", "class": SAGELinkPredictor, "path": "src/models/graphsage_best.pt", "type": "gnn", "in": full_x.size(1)},
        {"name": "GAT", "class": GATLinkPredictor, "path": "src/models/gat_best.pt", "type": "gnn", "in": full_x.size(1), "args": {"heads": 4, "hidden_channels": 128}},
        {"name": "MultiTask", "class": MultiTaskGNN, "path": "src/models/multitask_best.pt", "type": "multitask", "in": 769}
    ]

    for config in model_configs:
        print(f"Evaluating {config['name']}...")
        args = config.get("args", {"hidden_channels": 256})
        model = config["class"](in_channels=config["in"], **args).to(device)
        
        if os.path.exists(config["path"]):
            model.load_state_dict(torch.load(config["path"], map_location=device))
            auc, acc = evaluate(model, config["type"])
            results["AUC"].append(auc)
            results["Accuracy"].append(acc)
            raw_results[config["name"]] = {"AUC": float(auc), "Accuracy": float(acc)}
            print(f"  -> AUC: {auc:.4f}, Acc: {acc:.4f}")
        else:
            print(f"  Warning: Weights missing for {config['name']} at {config['path']}")
            results["AUC"].append(0)
            results["Accuracy"].append(0)
            raw_results[config["name"]] = {"AUC": 0, "Accuracy": 0}

    # Save to JSON
    import json
    with open("results_comparison.json", "w") as f:
        json.dump(raw_results, f, indent=4)

    # 4. Visualization
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(results["Models"]))
    width = 0.35
    
    rects1 = ax.bar(x - width/2, results["AUC"], width, label='Test AUC', color='#8B5CF6')
    rects2 = ax.bar(x + width/2, results["Accuracy"], width, label='Test Accuracy', color='#A3E635')
    
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison: RSEARCH-GNN-RAG')
    ax.set_xticks(x)
    ax.set_xticklabels(results["Models"])
    ax.legend(loc='lower right')
    ax.set_ylim(0.5, 1.0)
    
    # Add values on top of bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f'{height:.3f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), 
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)

    autolabel(rects1)
    autolabel(rects2)
    
    plt.tight_layout()
    plt.savefig('comparison.png', dpi=300)
    print("\n✅ Comparison chart saved as comparison.png")

if __name__ == "__main__":
    benchmark_all()
