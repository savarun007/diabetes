import torch
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, f1_score, precision_score, recall_score

# Use relative import for the model file
from .model import MLP

def evaluate_model():
    """Loads the trained model and test data to evaluate performance."""
    
    # --- 1. Load Model and Test Data ---
    print("Loading model and test data...")
    model = MLP(input_size=21, hidden_size1=32, hidden_size2=16, output_size=1)
    model.load_state_dict(torch.load('models/pytorch_mlp_v1.pth'))
    model.eval() # Set model to evaluation mode

    X_test_tensor = torch.load('models/X_test_tensor.pt')
    y_test_tensor = torch.load('models/y_test_tensor.pt')
    # We use .numpy() to convert tensors for scikit-learn functions
    y_test_numpy = y_test_tensor.numpy()

    # --- 2. Get Model Predictions (Probabilities) ---
    print("Getting model predictions...")
    with torch.no_grad():
        y_scores = model(X_test_tensor)
        y_probs = torch.sigmoid(y_scores).numpy().flatten()

    # --- 3. Generate and Plot Precision-Recall Curve ---
    print("Generating Precision-Recall curve...")
    precisions, recalls, thresholds = precision_recall_curve(y_test_numpy, y_probs)

    plt.figure(figsize=(10, 7))
    plt.plot(thresholds, precisions[:-1], "b--", label="Precision")
    plt.plot(thresholds, recalls[:-1], "g-", label="Recall")
    plt.title('Precision-Recall vs. Threshold')
    plt.xlabel('Threshold')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True)
    plt.savefig('reports/figures/precision_recall_curve.png')
    print("Curve saved to reports/figures/precision_recall_curve.png")

    # --- 4. Test Different Thresholds ---
    print("\n--- Evaluating different thresholds ---")
    for threshold in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        y_pred_custom = (y_probs > threshold).astype(int)
        precision = precision_score(y_test_numpy, y_pred_custom, zero_division=0)
        recall = recall_score(y_test_numpy, y_pred_custom, zero_division=0)
        f1 = f1_score(y_test_numpy, y_pred_custom, zero_division=0)
        print(f"Threshold: {threshold:.1f} -> Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1:.4f}")

if __name__ == '__main__':
    evaluate_model()