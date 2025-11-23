import pandas as pd
import joblib

# Load model and scaler
model = joblib.load("models/default_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# ---- PREDICT FUNCTION ----
def predict_single(input_data):

    # Convert to DataFrame
    input_df = pd.DataFrame([input_data])

    # Calculate solvency ratio (MUST be included)
    input_df["solvency_ratio"] = input_df["income"] / (input_df["loan_amount"] + 1)

    # Ensure column order EXACTLY matches training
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

    input_df = input_df[FEATURES]

    # Scale (remove column names)
    scaled = scaler.transform(input_df.values)

    # Predict using model
    default_prob = model.predict_proba(scaled)[0][1]
    default_class = int(model.predict(scaled)[0])

    # Risk levels based on prob
    if default_prob < 0.15:
        risk = "Low"
    elif default_prob < 0.35:
        risk = "Medium"
    else:
        risk = "High"

    return {
    "default_probability": float(round(default_prob, 4)),
    "defaulted": int(default_class),
    "risk_category": risk
}

# ---- DEMO RUN ----
if __name__ == "__main__":
    sample = {
        "age": 30,
        "income": 85000,
        "credit_score": 690,
        "loan_amount": 120000,
        "interest_rate": 10.5,
        "loan_term_months": 36,
        "employment_years": 4
    }

    result = predict_single(sample)
    print("Prediction Result:")
    print(result)
