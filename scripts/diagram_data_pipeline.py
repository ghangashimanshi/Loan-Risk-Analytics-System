import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Arrow

plt.figure(figsize=(14, 8))
plt.title("Data Pipeline Diagram", fontsize=16, pad=20)

def box(x, y, text, width=260, height=60):
    plt.gca().add_patch(FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.3",
        linewidth=2,
        edgecolor="black",
        facecolor="#dce7f9"
    ))
    plt.text(x + width/2, y + height/2, text,
             ha="center", va="center", fontsize=11)

def arrow(x1, y1, x2, y2):
    plt.annotate("", xy=(x2, y2), xytext=(x1, y1),
                 arrowprops=dict(arrowstyle="->", lw=2))

# Boxes
box(100, 600, "Loan Dataset (CSV)")
box(100, 500, "Data Cleaning\n+ Missing Value Handling")
box(100, 400, "Feature Selection\n(8 selected features)")
box(100, 300, "Train-Test Split")
box(100, 200, "Scaling\n(StandardScaler)")
box(20, 100, "Model 1:\nLogistic Regression")
box(260, 100, "Model 2:\nRandom Forest")
box(100, 20, "Save Models\n(.pkl files)")

# Arrows (vertical)
arrow(230, 600, 230, 560)
arrow(230, 500, 230, 460)
arrow(230, 400, 230, 360)
arrow(230, 300, 230, 260)
arrow(230, 200, 230, 160)

# Arrows to two models
arrow(230, 200, 90, 160)
arrow(230, 200, 370, 160)

# Arrows from models to saved files
arrow(90, 100, 230, 60)
arrow(370, 100, 230, 60)

plt.gca().set_xlim(0, 520)
plt.gca().set_ylim(0, 700)
plt.axis("off")

plt.savefig("visuals/data_pipeline.png", dpi=300, bbox_inches="tight")
plt.close()

print("Data Pipeline Diagram saved to visuals/data_pipeline.png")
