import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.figure(figsize=(14, 9))   # <-- wider figure to avoid cutting

def box(x, y, text):
    plt.gca().add_patch(FancyBboxPatch((x, y), 3.5, 0.8,
        boxstyle="round,pad=0.3", linewidth=1.5, edgecolor="#5A5A5A",
        facecolor="#E8F1FC"))
    plt.text(x + 1.75, y + 0.4, text, ha="center", va="center", fontsize=10)

# Boxes
box(5.5, 7, "User Input (Frontend)")
box(5.5, 6, "Frontend (HTML + JS)")
box(5.5, 5, "API Layer (Flask)")
box(3, 4, "Model 1:\nLogistic Regression")
box(8, 4, "Model 2:\nRandom Forest")
box(5.5, 3, "Scaler + Preprocessing")
box(5.5, 2, "Prediction Output")

# Connections
plt.arrow(7.25, 7, 0, -0.3, width=0.01, color="black")
plt.arrow(7.25, 6, 0, -0.3, width=0.01, color="black")
plt.arrow(7.25, 5, -2.5, -0.2, width=0.01, color="black")
plt.arrow(7.25, 5, 2.5, -0.2, width=0.01, color="black")
plt.arrow(3 + 1.75, 4, 2.5, -0.5, width=0.01, color="black")
plt.arrow(8 + 1.75, 4, -2.5, -0.5, width=0.01, color="black")
plt.arrow(7.25, 3, 0, -0.3, width=0.01, color="black")

plt.title("Project Architecture Diagram", fontsize=14, pad=20)
plt.axis("off")

plt.savefig("visuals/project_architecture.png", bbox_inches="tight")
plt.close()

print("Fixed Project Architecture Diagram saved!")
