import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)

# Paths
DATA_PATH = "data/loan_data.csv"
MODEL_DIR = "models"
VIS_DIR = "visuals"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)

# Load dataset
print("📌 Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(df.head())

# Features & Target
FEATURES = [
    "age",
    "income",
    "credit_score",
    "loan_amount",
    "interest_rate",
    "loan_term_months",
    "employment_years",
    "solvency_ratio"
]

TARGET = "defaulted"

X = df[FEATURES]
y = df[TARGET]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Random Forest
print("🌲 Training Random Forest model...")
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42,
    class_weight="balanced"
)

rf.fit(X_train_scaled, y_train)

# Predictions
y_pred = rf.predict(X_test_scaled)
y_proba = rf.predict_proba(X_test_scaled)[:, 1]

# Metrics
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)

print("\n📊 RANDOM FOREST PERFORMANCE")
print("Accuracy:", acc)
print("Precision:", prec)
print("Recall:", rec)
print("F1 Score:", f1)
print("ROC AUC:", roc_auc)

# Save Metrics
with open("models/random_forest_metrics.txt", "w") as f:
    f.write(f"Accuracy: {acc}\n")
    f.write(f"Precision: {prec}\n")
    f.write(f"Recall: {rec}\n")
    f.write(f"F1 Score: {f1}\n")
    f.write(f"ROC AUC: {roc_auc}\n")

# Save model + scaler
joblib.dump(rf, "models/random_forest.pkl")
joblib.dump(scaler, "models/random_forest_scaler.pkl")

print("\n💾 Saved random_forest.pkl & random_forest_scaler.pkl")

# ROC plot
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(figsize=(6, 6))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0, 1], [0, 1], "k--")
plt.title("Random Forest ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.savefig("visuals/random_forest_roc.png")
plt.close()

print("📈 ROC curve saved to visuals/random_forest_roc.png")
print("\n🌲 Random Forest Training Completed Successfully!")
