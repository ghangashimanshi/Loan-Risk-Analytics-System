from flask import Flask, request, jsonify
import joblib
import numpy as np
import pandas as pd
from flask_cors import CORS


# Load model and scaler
MODEL_PATH = "models/default_model.pkl"
SCALER_PATH = "models/scaler.pkl"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

app = Flask(__name__)
CORS(app)


# The exact feature order used during model training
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

def preprocess(input_data):
    df = pd.DataFrame([input_data], columns=FEATURES)
    scaled = scaler.transform(df)
    return scaled

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json

        # Preprocess input
        X = preprocess(data)

        # Model predictions
        prob = model.predict_proba(X)[0][1]
        pred_class = int(model.predict(X)[0])

        # Risk category logic
        if prob < 0.15:
            risk = "Low"
        elif prob < 0.35:
            risk = "Medium"
        else:
            risk = "High"

        return jsonify({
            "default_probability": round(float(prob), 4),
            "defaulted": pred_class,
            "risk_category": risk
        })

    except Exception as e:
        return jsonify({"error": str(e)})

@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Loan Risk Prediction API is running!"})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
