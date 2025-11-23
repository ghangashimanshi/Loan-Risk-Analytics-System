import sqlite3
import pandas as pd
import matplotlib.pyplot as plt

# Connect to SQLite database
conn = sqlite3.connect('data/loan_data.db')


# 1. Default Rate

query_default_rate = """
SELECT ROUND(AVG(defaulted) * 100, 2) AS default_rate
FROM loans;
"""

default_rate = pd.read_sql(query_default_rate, conn)
print("Default Rate (%):")
print(default_rate)

plt.figure(figsize=(5,5))
plt.bar(['Default Rate'], default_rate['default_rate'], edgecolor='black')
plt.title('Overall Default Rate (%)')
plt.ylabel('Percentage')
plt.savefig('visuals/default_rate.png')
plt.close()


# 2. Solvency Ratio

query_solvency = """
SELECT ROUND(AVG(solvency_ratio) * 100, 2) AS solvency_percentage
FROM loans;
"""

solvency = pd.read_sql(query_solvency, conn)
print("Average Solvency Ratio (%):")
print(solvency)

plt.figure(figsize=(5,5))
plt.bar(['Solvency Ratio'], solvency['solvency_percentage'], edgecolor='black')
plt.title('Average Solvency Ratio (%)')
plt.ylabel('Percentage')
plt.savefig('visuals/solvency_ratio.png')
plt.close()


# 3. Risk Category Distribution

query_risk = """
SELECT risk_category, COUNT(*) as total
FROM loans
GROUP BY risk_category;
"""

risk = pd.read_sql(query_risk, conn)
print("Risk Category Distribution:")
print(risk)

plt.figure(figsize=(6,6))
plt.pie(risk['total'], labels=risk['risk_category'], autopct='%1.1f%%')
plt.title('Risk Category Distribution')
plt.savefig('visuals/risk_category_distribution.png')
plt.close()


# 4. Loan Exposure

query_exposure = """
SELECT SUM(loan_amount) AS total_exposure
FROM loans;
"""

exposure = pd.read_sql(query_exposure, conn)
print("Total Loan Exposure:")
print(exposure)

plt.figure(figsize=(6,5))
plt.bar(['Loan Exposure'], exposure['total_exposure'], edgecolor='black')
plt.title('Total Loan Exposure')
plt.ylabel('Amount')
plt.savefig('visuals/loan_exposure.png')
plt.close()

conn.close()

print("\nAll analysis completed and charts saved in /visuals folder.")
