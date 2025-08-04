import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score
from torch.utils.data import DataLoader

# Use relative imports for modules within the same package
from .dataset import DiabetesDataset
from .model import MLP

def main():
    """Main function to run the training and evaluation pipeline."""
    
    # --- 1. Load and Preprocess Data ---
    print("Loading and preprocessing data...")
    df = pd.read_csv('data/diabetes_binary_health_indicators_BRFSS2015.csv')
    
    print("\nClass distribution:")
    print(df['Diabetes_binary'].value_counts(normalize=True))
    
    X = df.drop('Diabetes_binary', axis=1)
    y = df['Diabetes_binary']
    
    cols_to_scale = [col for col in X.columns if X[col].nunique() > 2]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
    X_test[cols_to_scale] = scaler.transform(X_test[cols_to_scale])
    
    X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1)
    X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1)

    # --- 2. Create Dataset and DataLoader instances ---
    BATCH_SIZE = 64
    train_dataset = DiabetesDataset(X_train_tensor, y_train_tensor)
    test_dataset = DiabetesDataset(X_test_tensor, y_test_tensor)
    train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # --- 3. Initialize Model and Optimizer ---
    INPUT_SIZE = X_train.shape[1]
    HIDDEN_SIZE1 = 32
    HIDDEN_SIZE2 = 16
    OUTPUT_SIZE = 1
    LEARNING_RATE = 0.001
    EPOCHS = 50

    model = MLP(INPUT_SIZE, HIDDEN_SIZE1, HIDDEN_SIZE2, OUTPUT_SIZE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- 4. Calculate and Apply Class Weight ---
    neg_count = y_train.value_counts()[0]
    pos_count = y_train.value_counts()[1]
    pos_weight = torch.tensor([neg_count / pos_count], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    print(f"\nClass weight for 'diabetes' class: {pos_weight.item():.2f}")
    print("Starting model training with class weighting...")

    # --- 5. Training and Evaluation Loop ---
    for epoch in range(EPOCHS):
        model.train()
        for features, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for features, labels in test_loader:
                outputs = model(features)
                predicted = (torch.sigmoid(outputs) > 0.5).float()
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        accuracy = 100 * (torch.tensor(all_preds) == torch.tensor(all_labels)).sum().item() / len(all_labels)
        precision = precision_score(all_labels, all_preds, zero_division=0)
        recall = recall_score(all_labels, all_preds, zero_division=0)
        f1 = f1_score(all_labels, all_preds, zero_division=0)
        
        # Only print results every 5 epochs to reduce clutter
        if (epoch + 1) % 5 == 0:
            print(f'Epoch [{epoch+1}/{EPOCHS}], Accuracy: {accuracy:.2f}%, Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1:.4f}')

    print("\nTraining finished!")

    # --- 6. Save Model, Scaler, and Test Data ---
    torch.save(model.state_dict(), 'models/pytorch_mlp_v1.pth')
    print("Model saved to models/pytorch_mlp_v1.pth")
    
    joblib.dump(scaler, 'models/scaler.pkl')
    print("Scaler saved to models/scaler.pkl")
    
    torch.save(X_test_tensor, 'models/X_test_tensor.pt')
    torch.save(y_test_tensor, 'models/y_test_tensor.pt')
    print("Test data saved to 'models/' directory.")

if __name__ == '__main__':
    main()