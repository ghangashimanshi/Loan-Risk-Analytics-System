import pandas as pd
import sqlite3

# Load the CSV file
df = pd.read_csv('data/loan_data.csv')

# Create a connection to SQLite database
conn = sqlite3.connect('data/loan_data.db')
cursor = conn.cursor()

# Create the loans table
cursor.execute('''
CREATE TABLE IF NOT EXISTS loans (
    loan_id INTEGER PRIMARY KEY,
    age INTEGER,
    income INTEGER,
    credit_score INTEGER,
    loan_amount INTEGER,
    interest_rate REAL,
    loan_term_months INTEGER,
    employment_years INTEGER,
    default_probability REAL,
    defaulted INTEGER,
    solvency_ratio REAL,
    risk_category TEXT
)
''')

conn.commit()

# Insert data into the loans table
df.to_sql('loans', conn, if_exists='replace', index=False)

conn.commit()
conn.close()

print("Database created and data loaded successfully!")
