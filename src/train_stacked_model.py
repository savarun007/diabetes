import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.pipeline import make_pipeline

# Import the models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from lightgbm import LGBMClassifier

def run_stacked_model():
    """Builds, trains, and evaluates a stacked ensemble model."""
    
    # --- 1. Load and Prepare Data ---
    print("Loading and preparing data...")
    df = pd.read_csv('data/diabetes_binary_health_indicators_BRFSS2015.csv')
    
    X = df.drop('Diabetes_binary', axis=1)
    y = df['Diabetes_binary']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # We will use pipelines to handle scaling within the model itself
    
    # --- 2. Define Base Models (The Specialists) ---
    # We use class_weight='balanced' so each specialist provides a useful, recall-focused opinion
    base_models = [
        ('logistic_regression', make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=1000))),
        ('random_forest', RandomForestClassifier(class_weight='balanced', random_state=42)),
        ('lightgbm', LGBMClassifier(class_weight='balanced', random_state=42))
    ]
    
    # --- 3. Define the Meta-Model (The Chief of Medicine) ---
    # This model combines the predictions from the base models.
    # A simple logistic regression is a common and effective choice.
    meta_model = LogisticRegression()
    
    # --- 4. Create and Train the Stacking Ensemble ---
    print("\n--- Building and Training the Stacked 'Super Model' ---")
    stacked_model = StackingClassifier(
        estimators=base_models, 
        final_estimator=meta_model, 
        cv=5 # Use cross-validation for more robust predictions from base models
    )
    
    # Train the entire stack
    stacked_model.fit(X_train, y_train)
    
    # --- 5. Evaluate the Final Model ---
    print("\n--- Evaluating the Stacked Model ---")
    y_pred = stacked_model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"--- Final Results ---")
    print(f"  Accuracy:  {accuracy:.2%}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    print("---------------------------------")

if __name__ == '__main__':
    run_stacked_model()