import matplotlib.pyplot as plt

plt.figure(figsize=(10, 10))
plt.title("Model Training Pipeline Diagram", fontsize=16, pad=20)

# List of steps
steps = [
    "Load Dataset (CSV)",
    "Data Cleaning + Handling Missing Values",
    "Feature Selection (8 Features)",
    "Train-Test Split (80/20)",
    "Scaling (StandardScaler)",
    "Model 1: Logistic Regression Training",
    "Model 2: Random Forest Training",
    "Save Trained Models (.pkl files)"
]

# Coordinates for vertical layout
y_positions = list(range(len(steps), 0, -1))

for i, (step, y) in enumerate(zip(steps, y_positions)):
    plt.text(
        0.5, y,
        step,
        fontsize=12,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#dde8f0")
    )

    # Draw arrows (except for last step)
    if i < len(steps) - 1:
        plt.annotate(
            "",
            xy=(0.5, y - 1),
            xytext=(0.5, y - 0.2),
            arrowprops=dict(arrowstyle="->", lw=1.5)
        )

plt.axis("off")
plt.xlim(0, 1)
plt.ylim(0, len(steps) + 1)

plt.savefig("visuals/model_training_pipeline.png", dpi=300, bbox_inches="tight")
plt.close()

print("Model Training Pipeline Diagram saved to visuals/model_training_pipeline.png")
