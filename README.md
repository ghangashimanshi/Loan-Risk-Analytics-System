LOAN RISK ANALYTICS SYSTEM

A complete end-to-end machine learning system that analyzes borrower lending behavior, predicts default probability, classifies risk categories, and provides insights such as solvency trends and portfolio exposure.
Built using Python, SQL, Pandas, NumPy, Flask, Matplotlib, and Scikit-Learn.

🚀 Project Overview

This project analyzes 10,000+ synthetic loan records to identify:

1. Borrower risk patterns

2. Solvency trends

3. Default probability

4. Feature importance

5. Model performance metrics

6. Portfolio-level insights

It includes data preprocessing, model training (Logistic Regression + Random Forest), visualization dashboards, SQL analysis, and a prediction API with a frontend form.

✨ Key Features

🔹 1. Data Pipeline

Loan data cleaning

Handling missing values

Feature selection (8 core features)

Train–test split

Scaling with StandardScaler

🔹 2. Machine Learning Models

Logistic Regression (baseline model)

Random Forest Classifier (advanced model)

Performance metrics saved in /models

Default probability prediction

Risk category classification (Low/Medium/High)

🔹 3. Visual Analytics

Automatically generated from Python scripts:

Default Rate Distribution

Feature Importance

Loan Exposure

Risk Category Distribution

ROC Curves

Model Comparison Table

🔹 4. SQL Analysis

Includes queries for:

Default rate calculation

Customer solvency ratio

Portfolio exposure

Risk segmentation

🔹 5. API + Frontend

Flask API → /predict endpoint

Simple HTML + JS frontend

Real-time ML predictions


🔧 Tech Stack

Languages: Python, SQL
Libraries: Pandas, NumPy, Matplotlib, Scikit-Learn, Flask, Joblib
Tools: VS Code, SQLite
Deployment Ready: Yes (can be deployed to Render / Railway later)

🧪 How to Run the Project

1. Install Dependencies
pip install -r requirements.txt

2. Train Models
python scripts/train_model.py
python scripts/train_random_forest.py

3. Run API
python scripts/api.py

4. Run Frontend
cd frontend
python -m http.server 8000


Visit:
👉 http://127.0.0.1:8000


🎯 Results & Impact

Default prediction accuracy improved by ~40% using Random Forest

Clear risk segmentation (Low/Medium/High)

Actionable insights for lending decisions

Scalable system suitable for real-world credit risk modeling
