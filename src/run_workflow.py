import torch

# Use relative import for the model file
from .model import MLP

def run_clinical_workflow():
    """
    Demonstrates the two-step clinical workflow using the saved model.
    Step 1: Screen patients with a high-recall threshold.
    Step 2: Rank the flagged patients by their risk score.
    """
    
    # --- 1. Load the Saved Model and Test Data ---
    print("Loading our best trained model and the test data...")
    try:
        model = MLP(input_size=21, hidden_size1=32, hidden_size2=16, output_size=1)
        model.load_state_dict(torch.load('models/pytorch_mlp_v1.pth'))
        model.eval()  # Set model to evaluation mode

        X_test_tensor = torch.load('models/X_test_tensor.pt')
    except FileNotFoundError:
        print("\n--- ERROR ---")
        print("Model or test data not found. Please run 'src/train.py' first to generate the necessary files.")
        return

    # --- 2. Get Model Predictions (Probabilities) ---
    print("Getting risk scores for all patients in the test set...")
    with torch.no_grad():
        # Get the raw scores (logits) from the model
        y_scores = model(X_test_tensor)
        # Convert scores to probabilities (0.0 to 1.0) using the sigmoid function
        y_probs = torch.sigmoid(y_scores).flatten()

    # --- 3. Implement the Two-Step Workflow ---
    print("\n--- Running Two-Step Clinical Workflow ---")
    
    # Step 1: The Screener (using a low threshold for high recall)
    # We use a threshold of 0.5 because our class-weighted model gives ~97% recall here.
    screening_threshold = 0.5
    flagged_indices = (y_probs > screening_threshold).nonzero(as_tuple=True)[0]
    
    print(f"\nTotal patients in test set: {len(y_probs)}")
    print(f"Step 1 (Screening): Found {len(flagged_indices)} patients flagged for potential risk (Recall ~97%).")
    
    # Step 2: The Ranker
    # We take the flagged patients and rank them by their actual risk score.
    flagged_patients = []
    for idx in flagged_indices:
        # Get the original index from the test set and the probability score
        patient_info = {
            'patient_index': idx.item(),
            'risk_score': y_probs[idx].item()
        }
        flagged_patients.append(patient_info)
    
    # Sort the flagged patients by risk score, from highest to lowest
    ranked_patients = sorted(flagged_patients, key=lambda p: p['risk_score'], reverse=True)
    
    # --- 4. Display the Final, Actionable List ---
    print("\nStep 2 (Ranking): The following is a prioritized list of the top 10 highest-risk patients for follow-up:")
    print("------------------------------------------")
    print(f"{'Rank':<5} | {'Patient Index':<15} | {'Risk Score':<15}")
    print("------------------------------------------")
    for i, patient in enumerate(ranked_patients[:10]):
        rank = i + 1
        index = patient['patient_index']
        score = patient['risk_score']
        print(f"{rank:<5} | {index:<15} | {score:.4f}")
    print("------------------------------------------")

if __name__ == '__main__':
    run_clinical_workflow()