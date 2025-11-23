import matplotlib.pyplot as plt

# Read Logistic Regression metrics
with open("models/metrics.txt", "r") as f:
    log_lines = f.readlines()

# Read Random Forest metrics
with open("models/random_forest_metrics.txt", "r") as f:
    rf_lines = f.readlines()

def extract_value(lines, metric):
    for line in lines:
        if metric in line:
            return float(line.split(":")[1].strip())
    return None

metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC AUC"]

log_values = [extract_value(log_lines, m) for m in metrics]
rf_values = [extract_value(rf_lines, m) for m in metrics]

# Create comparison table
fig, ax = plt.subplots(figsize=(12, 4))   # 🔥 bigger width fixes the cut

table_data = [log_values, rf_values]

ax.axis("off")
table = ax.table(
    cellText=table_data,
    rowLabels=["Logistic Regression", "Random Forest"],
    colLabels=metrics,
    cellLoc="center",
    loc="center"
)

table.scale(1.4, 1.4)   # 🔥 enlarge table for readability

plt.title("Model Comparison Table", pad=30)

# 🔥 Add padding so the table doesn't get cut
plt.tight_layout(pad=4.0)

plt.savefig("visuals/model_comparison.png", dpi=300, bbox_inches="tight")
plt.close()

print("Model comparison table saved to visuals/model_comparison.png")
