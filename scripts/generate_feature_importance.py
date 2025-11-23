import joblib
import numpy as np
import matplotlib.pyplot as plt

# Load model and scaler
MODEL_PATH = "models/default_model.pkl"
SCALER_PATH = "models/scaler.pkl"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# The feature names (same order used during training)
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

# Logistic Regression coefficients
coeffs = model.coef_[0]

# Sort by importance
sorted_idx = np.argsort(np.abs(coeffs))[::-1]
sorted_features = [FEATURES[i] for i in sorted_idx]
sorted_importance = np.abs(coeffs)[sorted_idx]

# Plot
plt.figure(figsize=(10,6))
plt.bar(sorted_features, sorted_importance)
plt.xticks(rotation=45)
plt.title("Feature Importance (Logistic Regression Coefficients)")
plt.ylabel("Importance")
plt.tight_layout()

# Save the plot
plt.savefig("visuals/feature_importance.png")
plt.close()

print("Feature importance graph saved to visuals/feature_importance.png")
