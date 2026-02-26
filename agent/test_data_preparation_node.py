import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Create test directories
Path("data/raw").mkdir(parents=True, exist_ok=True)
Path("data/cleaned").mkdir(parents=True, exist_ok=True)
Path("logs").mkdir(parents=True, exist_ok=True)

# ===== CREATE MESSY TEST DATA =====
print("Creating messy test dataset...")

df_test = pd.DataFrame({
    "Customer ID": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "  Customer Age  ": [25, 30, np.nan, 40, 150, 28, np.nan, 35, 200, 32],
    "Monthly$Charges": [50.5, 60.0, 55.0, np.nan, 70.0, 58.0, 62.0, np.nan, 65.0, 59.0],
    "Total_Revenue": [500, 600, 550, 700, 5000, 580, 620, 650, 10000, 590],
    "City": ["NYC", "LA", np.nan, "SF", "NYC", np.nan, "LA", "SF", "NYC", "LA"],
    "Churn": [0, 0, 0, 1, 0, 0, 1, 0, 1, 0]
})

# Save test data
test_data_path = "data/raw/test_data.csv"
df_test.to_csv(test_data_path, index=False)
print(f"Test data saved to: {test_data_path}")
print(f"Shape: {df_test.shape}")
print("\nSample:")
print(df_test.head())
print("\nMissing values:")
print(df_test.isnull().sum())
print("\n" + "="*70 + "\n")

# ===== IMPORT AND TEST NODE =====
# Add current directory to path for imports
sys.path.insert(0, '.')

# Import the node (assuming all files are in current directory for testing)
# Note: You'll need to adjust imports in the node file to match your structure

print("Testing requires:")
print("1. All tool files (fix_column_names.py, etc.) in current directory")
print("2. state.py in current directory")
print("3. data_preparation_node.py in current directory")
print("4. Ollama running with qwen2.5:7b model")
print("5. langchain-ollama installed: pip install langchain-ollama")
print("\nOnce setup is complete, uncomment and run the test below:\n")


# Uncomment to test:
from state import AgentState
from nodes.data_preparation_node import data_preparation_node

# Create initial state
test_state = {
    "data_file_path": "data/raw/test_data.csv",
    "problem_statement": "Predict customer churn based on usage patterns",
    "prediction_type": "classification",
    "target_label": "Churn",
    "expected_metrics": {"recall": 0.85, "f1": 0.80},
    "data_schema": None,
    "cleaned_data_path": None,
    "data_preparation_log_path": None,
    "current_node": None,
    "error_log": [],
    "node_logs": [],
    "pipeline_status": "running",
}

# Run node
result_state = data_preparation_node(test_state)

# Check results
print("\\n" + "="*70)
print("TEST RESULTS")
print("="*70)
print(f"Status: {result_state['pipeline_status']}")
print(f"Cleaned data: {result_state['cleaned_data_path']}")
print(f"Log file: {result_state['data_preparation_log_path']}")
print(f"Errors: {result_state['error_log']}")

# Load and check cleaned data
if result_state['cleaned_data_path']:
    df_cleaned = pd.read_csv(result_state['cleaned_data_path'])
    print(f"\\nCleaned data shape: {df_cleaned.shape}")
    print("\\nCleaned columns:")
    print(df_cleaned.columns.tolist())
    print("\\nMissing values:")
    print(df_cleaned.isnull().sum())
