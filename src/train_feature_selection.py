import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.pipeline import make_pipeline

# Import the models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from lightgbm import LGBMClassifier

def run_feature_selection_test():
    """Trains the stacked model on a reduced set of features."""
    
    # --- 1. Load Data ---
    print("Loading and preparing data...")
    df = pd.read_csv('data/diabetes_binary_health_indicators_BRFSS2015.csv')
    
    X = df.drop('Diabetes_binary', axis=1)
    y = df['Diabetes_binary']

    # --- NEW: Feature Selection Step ---
    features_to_drop = ['AnyHealthcare', 'NoDocbcCost', 'Education', 'Income']
    X = X.drop(columns=features_to_drop)
    print(f"\nRemoved the following features: {features_to_drop}")
    print(f"New number of features: {X.shape[1]}")
    # ------------------------------------
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
        
    # --- 2. Define Base Models ---
    base_models = [
        ('logistic_regression', make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=1000))),
        ('random_forest', RandomForestClassifier(class_weight='balanced', random_state=42)),
        ('lightgbm', LGBMClassifier(class_weight='balanced', random_state=42))
    ]
    
    # --- 3. Define the Meta-Model ---
    meta_model = LogisticRegression()
    
    # --- 4. Create and Train the Stacking Ensemble ---
    print("\n--- Building and Training the Stacked Model with selected features ---")
    stacked_model = StackingClassifier(
        estimators=base_models, 
        final_estimator=meta_model, 
        cv=5
    )
    
    stacked_model.fit(X_train, y_train)
    
    # --- 5. Evaluate the Final Model ---
    print("\n--- Evaluating the Feature Selection Model ---")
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
    run_feature_selection_test()