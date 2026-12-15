
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os

steps = [
    "UCI AI4I Dataset",
    "Data Analysis",
    "Data Preprocessing",
    "Feature Encoding",
    "Train and Test Split",
    "Random Forest Model",
    "Model Evaluation",
    "Save Trained Model",
    "Streamlit Application",
    "Enter Sensor Readings",
    "Predict Failure Probability",
    "Apply 30% Alert Threshold",
    "Display Prediction and Alert"
]

colors = [
    "#D6EAF8", "#D5F5E3", "#E8DAEF",
    "#FCF3CF", "#D6EAF8", "#FADBD8",
    "#D5F5E3", "#E8DAEF", "#D6EAF8",
    "#FCF3CF", "#FADBD8", "#E8DAEF",
    "#D5F5E3"
]

fig, ax = plt.subplots(figsize=(10, 18))
ax.set_xlim(0, 10)
ax.set_ylim(-0.5, 14)
ax.axis("off")

for i, step in enumerate(steps):
    y = 13 - i

    box = FancyBboxPatch(
        (2, y - 0.35), 6, 0.55,
        boxstyle="round,pad=0.08",
        edgecolor="black",
        facecolor=colors[i],
        linewidth=1.5
    )
    ax.add_patch(box)

    ax.text(
        5, y - 0.08, step,
        ha="center", va="center",
        fontsize=11, fontweight="bold"
    )

    if i < len(steps) - 1:
        ax.annotate(
            "",
            xy=(5, y - 0.55),
            xytext=(5, y - 0.42),
            arrowprops=dict(arrowstyle="->", linewidth=1.8)
        )

ax.set_title(
    "AI-Based Industrial IoT Anomaly Detection\nSystem Architecture",
    fontsize=15, fontweight="bold", pad=20
)

os.makedirs("reports/figures", exist_ok=True)

plt.tight_layout()
plt.savefig(
    "reports/figures/system_architecture.png",
    dpi=300,
    bbox_inches="tight"
)

print("System architecture PNG created successfully!")
plt.show()
