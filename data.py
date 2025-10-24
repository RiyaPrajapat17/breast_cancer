import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score, f1_score
import numpy as np
import matplotlib.pyplot as plt
import os

# --- 1. Load the dataset ---
try:
    # Assuming the file is named 'data.csv' and is in the working directory
    df = pd.read_csv("data.csv")
    print("Data loaded successfully.")
except Exception as e:
    print(f"Error loading data: {e}")
    # Exit if data cannot be loaded
    exit()

# --- 2. Data Preprocessing and Feature Engineering ---

# Drop unnecessary columns: 'id' and the all-NaN 'Unnamed: 32'
df_clean = df.drop(columns=['id', 'Unnamed: 32'], errors='ignore')

# Encode the target variable 'diagnosis': M (Malignant) -> 1, B (Benign) -> 0
df_clean['diagnosis'] = df_clean['diagnosis'].map({'M': 1, 'B': 0})

# Separate features (X) and target (y)
X = df_clean.drop('diagnosis', axis=1)
y = df_clean['diagnosis']

# --- 3. Train/Test Split and Standardize Features ---

# Split data (70% train, 30% test, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Standardize features (scale to mean=0, std=1)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- 4. Fit a Logistic Regression model ---
log_reg = LogisticRegression(random_state=42)
log_reg.fit(X_train_scaled, y_train)
print("\nLogistic Regression model fitted.")

# --- 5. Evaluate Model (Default Threshold 0.5) ---

# Get predicted class (default threshold 0.5)
y_pred_default = log_reg.predict(X_test_scaled)
# Get predicted probabilities for the positive class (Malignant -> 1)
y_prob = log_reg.predict_proba(X_test_scaled)[:, 1]

# Calculate metrics
cm_default = confusion_matrix(y_test, y_pred_default)
precision_default = precision_score(y_test, y_pred_default)
recall_default = recall_score(y_test, y_pred_default)
roc_auc = roc_auc_score(y_test, y_prob)
f1_default = f1_score(y_test, y_pred_default)

print("\n--- Evaluation (Default Threshold 0.5) ---")
print(f"ROC-AUC Score: {roc_auc:.4f}")
print(f"Confusion Matrix:\n{cm_default}")
print(f"Precision: {precision_default:.4f}")
print(f"Recall: {recall_default:.4f}")
print(f"F1-Score: {f1_default:.4f}")

# --- 6. Tune Threshold (Maximize F1-score) ---

# Test a range of thresholds
thresholds = np.linspace(0.01, 0.99, 100)
f1_scores = [f1_score(y_test, (y_prob >= t).astype(int)) for t in thresholds]

# Find the threshold that yields the maximum F1-score
best_threshold_index = np.argmax(f1_scores)
best_threshold = thresholds[best_threshold_index]
best_f1 = f1_scores[best_threshold_index]

print(f"\n--- Threshold Tuning ---")
print(f"Best Threshold (maximizing F1-score): {best_threshold:.4f}")

# Evaluate with the best threshold
y_pred_tuned = (y_prob >= best_threshold).astype(int)
cm_tuned = confusion_matrix(y_test, y_pred_tuned)
precision_tuned = precision_score(y_test, y_pred_tuned)
recall_tuned = recall_score(y_test, y_pred_tuned)
f1_tuned = f1_score(y_test, y_pred_tuned)

print(f"\n--- Evaluation (Tuned Threshold {best_threshold:.4f}) ---")
print(f"Confusion Matrix:\n{cm_tuned}")
print(f"Precision: {precision_tuned:.4f}")
print(f"Recall: {recall_tuned:.4f}")
print(f"F1-Score: {f1_tuned:.4f}")

# --- 7. Visualization of Threshold Tuning ---
plt.figure(figsize=(8, 5))
plt.plot(thresholds, f1_scores, label='F1-Score')
plt.axvline(best_threshold, color='r', linestyle='--', label=f'Best Threshold ({best_threshold:.2f})')
plt.title('F1-Score vs. Classification Threshold')
plt.xlabel('Threshold')
plt.ylabel('F1-Score')
plt.grid(True)
plt.legend()
plt.savefig('f1_score_vs_threshold.png')
plt.close() # Close plot to free memory

print("\nPlot 'f1_score_vs_threshold.png' saved.")