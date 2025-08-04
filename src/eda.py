import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def perform_eda():
    """
    Performs Exploratory Data Analysis on the balanced diabetes dataset.
    """
    # --- 1. Load the Data ---
    print("Loading data...")
    # Define the path to the data file
    file_path = 'data/diabetes_binary_5050split_health_indicators_BRFSS2015.csv'
    df = pd.read_csv(file_path)

    # --- 2. Initial Inspection ---
    print("\n--- Basic Information ---")
    print("Shape of the dataset:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())
    
    print("\nData Types and Non-Null Values:")
    df.info()

    # --- 3. Statistical Summary ---
    print("\n--- Descriptive Statistics ---")
    print(df.describe())

    # --- 4. Target Variable Analysis ---
    print("\n--- Target Variable Distribution (Diabetes_binary) ---")
    print(df['Diabetes_binary'].value_counts(normalize=True))
    
    # --- 5. Visualizations ---
    print("\nGenerating visualizations...")
    
    # Create the directory for figures if it doesn't exist
    figs_dir = 'reports/figures'
    os.makedirs(figs_dir, exist_ok=True)
    
    # Histograms for all features
    for col in df.columns:
        plt.figure(figsize=(8, 5))
        sns.histplot(df[col], kde=False, bins=20)
        plt.title(f'Distribution of {col}')
        plt.xlabel(col)
        plt.ylabel('Frequency')
        plt.savefig(os.path.join(figs_dir, f'{col}_distribution.png'))
        plt.close() # Close the plot to avoid displaying it in a GUI

    # Correlation Heatmap
    plt.figure(figsize=(18, 15))
    correlation_matrix = df.corr()
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm')
    plt.title('Correlation Matrix of All Features')
    plt.savefig(os.path.join(figs_dir, 'correlation_heatmap.png'))
    plt.close()
    
    print(f"\nVisualizations saved to '{figs_dir}' directory.")
    print("\nEDA script finished successfully!")


if __name__ == '__main__':
    perform_eda()