import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, roc_auc_score

df = pd.read_csv("data/loan_data.csv")

FEATURES = [
    "age", "income", "credit_score", "loan_amount",
    "interest_rate", "loan_term_months",
    "employment_years", "solvency_ratio"
]

X = df[FEATURES]
y = df["defaulted"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train model
model = LogisticRegression(max_iter=200)
model.fit(X_train_scaled, y_train)

# =============================
# 📌 1. ROC CURVE
# =============================
y_proba = model.predict_proba(X_test_scaled)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_proba)
auc_score = roc_auc_score(y_test, y_proba)

plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {auc_score:.2f})")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig("visuals/model_roc.png")
plt.close()

# =============================
# 📌 2. Default Rate
# =============================
plt.figure(figsize=(5, 5))
df["defaulted"].value_counts().plot(kind="bar")
plt.title("Default Rate")
plt.xticks([0, 1], ["Not Defaulted", "Defaulted"])
plt.savefig("visuals/default_rate.png")
plt.close()

# =============================
# 📌 3. Risk Category Distribution
# =============================
df["risk_category"] = pd.cut(
    df["credit_score"],
    bins=[300, 580, 670, 740, 800, 850],
    labels=["Poor", "Fair", "Good", "Very Good", "Excellent"]
)

plt.figure(figsize=(7, 5))
df["risk_category"].value_counts().plot(kind="bar")
plt.title("Risk Category Distribution")
plt.savefig("visuals/risk_category_distribution.png")
plt.close()

# =============================
# 📌 4. Loan Exposure
# =============================
plt.figure(figsize=(7, 5))
plt.scatter(df["credit_score"], df["loan_amount"], alpha=0.5)
plt.xlabel("Credit Score")
plt.ylabel("Loan Amount")
plt.title("Loan Exposure vs Credit Score")
plt.savefig("visuals/loan_exposure.png")
plt.close()

print("All charts generated successfully!")
