SELECT COUNT(*) AS total_loans
FROM loans;

SELECT 
    ROUND(AVG(defaulted) * 100, 2) AS default_rate_percentage
FROM loans;

SELECT 
    ROUND(AVG(solvency_ratio) * 100, 2) AS avg_solvency_percentage
FROM loans;

SELECT 
    risk_category,
    COUNT(*) AS total_customers
FROM loans
GROUP BY risk_category;

SELECT 
    risk_category,
    ROUND(AVG(credit_score), 2) AS avg_credit_score
FROM loans
GROUP BY risk_category;

SELECT *
FROM loans
WHERE default_probability > 0.6
ORDER BY default_probability DESC
LIMIT 20;

SELECT 
    SUM(loan_amount) AS total_exposure
FROM loans;

SELECT 
    CASE
        WHEN income < 50000 THEN 'Low Income'
        WHEN income BETWEEN 50000 AND 120000 THEN 'Middle Income'
        ELSE 'High Income'
    END AS income_group,
    SUM(loan_amount) AS total_exposure
FROM loans
GROUP BY income_group;

SELECT 
    employment_years,
    ROUND(AVG(defaulted) * 100, 2) AS default_rate
FROM loans
GROUP BY employment_years
ORDER BY employment_years;

SELECT 
    ROUND(interest_rate, 1) AS interest_rate_band,
    COUNT(*) AS total_loans
FROM loans
GROUP BY interest_rate_band
ORDER BY interest_rate_band;
