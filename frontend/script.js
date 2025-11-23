document.getElementById("predictForm").addEventListener("submit", async function(event) {
    event.preventDefault();

    const data = {
        age: parseInt(document.getElementById("age").value),
        income: parseFloat(document.getElementById("income").value),
        credit_score: parseInt(document.getElementById("credit_score").value),
        loan_amount: parseFloat(document.getElementById("loan_amount").value),
        interest_rate: parseFloat(document.getElementById("interest_rate").value),
        loan_term_months: parseInt(document.getElementById("loan_term_months").value),
        employment_years: parseInt(document.getElementById("employment_years").value),
        solvency_ratio: parseFloat(document.getElementById("solvency_ratio").value)
    };

    try {
        const response = await fetch("http://127.0.0.1:5000/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(data)
        });

        const result = await response.json();

        document.getElementById("resultBox").style.display = "block";
        document.getElementById("result").innerHTML = `
            <strong>Default Probability:</strong> ${result.default_probability}<br>
            <strong>Defaulted:</strong> ${result.defaulted}<br>
            <strong>Risk Category:</strong> ${result.risk_category}
        `;
    } catch (error) {
        document.getElementById("resultBox").style.display = "block";
        document.getElementById("result").innerHTML = "<strong>Error connecting to API.</strong>";
    }
});
