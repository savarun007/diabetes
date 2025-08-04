import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Import the models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from lightgbm import LGBMClassifier

def run_model_showdown():
    """Trains and evaluates several classic ML models."""
    
    # --- 1. Load and Prepare Data ---
    print("Loading and preparing data...")
    df = pd.read_csv('data/diabetes_binary_health_indicators_BRFSS2015.csv')
    
    X = df.drop('Diabetes_binary', axis=1)
    y = df['Diabetes_binary']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # --- 2. Scale Data ---
    # Tree models don't need scaling, but Logistic Regression does.
    # We'll scale the data for all models for a fair comparison.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # --- 3. Define Models ---
    # We use class_weight='balanced' to handle the imbalanced data automatically
    models = {
        "Logistic Regression": LogisticRegression(class_weight='balanced', max_iter=1000),
        "Random Forest": RandomForestClassifier(class_weight='balanced', random_state=42),
        "LightGBM": LGBMClassifier(class_weight='balanced', random_state=42)
    }
    
    # --- 4. Train and Evaluate Each Model ---
    print("\n--- Starting Model Showdown ---")
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Train the model
        model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test_scaled)
        
        # Evaluate performance
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        print(f"--- Results for {name} ---")
        print(f"  Accuracy:  {accuracy:.2%}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1 Score:  {f1:.4f}")
        print("---------------------------------")

if __name__ == '__main__':
    run_model_showdown()