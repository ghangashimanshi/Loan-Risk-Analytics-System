import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    classification_report,
)

# ==============================
# Paths (SAFE & CLEAN)
# ==============================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "loan_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
VIS_DIR = os.path.join(BASE_DIR, "visuals")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)

# ==============================
# Load dataset
# ==============================
print("\n📌 Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(df.head(), "\n")

# ==============================
# Features and target
# ==============================
FEATURES = [
    "age",
    "income",
    "credit_score",
    "loan_amount",
    "interest_rate",
    "loan_term_months",
    "employment_years",
    "solvency_ratio",
]

TARGET = "defaulted"

X = df[FEATURES]
y = df[TARGET]

# ==============================
# Train-test split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ==============================
# Scale features
# ==============================
print("📌 Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==============================
# Train model
# ==============================
print("📌 Training Logistic Regression model...\n")
model = LogisticRegression(
    solver="liblinear",
    class_weight="balanced",
    max_iter=1000
)
model.fit(X_train_scaled, y_train)

# ==============================
# Predictions
# ==============================
y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:, 1]

# ==============================
# Metrics
# ==============================
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)

print("📊 MODEL PERFORMANCE METRICS")
print("---------------------------------")
print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC AUC:   {roc_auc:.4f}")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ==============================
# Save metrics
# ==============================
with open(os.path.join(MODEL_DIR, "metrics.txt"), "w") as f:
    f.write(f"Accuracy: {acc}\n")
    f.write(f"Precision: {prec}\n")
    f.write(f"Recall: {rec}\n")
    f.write(f"F1 Score: {f1}\n")
    f.write(f"ROC AUC: {roc_auc}\n")

print("\n📁 Metrics saved to models/metrics.txt")

# ==============================
# Save model + scaler
# ==============================
joblib.dump(model, os.path.join(MODEL_DIR, "default_model.pkl"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

print("📦 Model and scaler saved inside /models")

# ==============================
# Save ROC Curve
# ==============================
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(figsize=(6,6))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0,1], [0,1], "k--")
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.savefig(os.path.join(VIS_DIR, "model_roc.png"))
plt.close()

print("📊 ROC plot saved to visuals/model_roc.png")
print("\n✅ Training pipeline completed successfully!")
