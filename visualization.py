import pandas as pd
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv("data/raw/ai4i2020.csv")

# Count machine failures
failure_counts = df["Machine failure"].value_counts()

# Create a bar chart
plt.figure(figsize=(7, 5))

plt.bar(
    ["No Failure", "Failure"],
    [failure_counts.get(0, 0), failure_counts.get(1, 0)],
    color=["green", "red"]
)

# Add chart title and labels
plt.title("Machine Failure Distribution")
plt.xlabel("Machine Condition")
plt.ylabel("Number of Machines")

# Display values on bars
for i, value in enumerate([
    failure_counts.get(0, 0),
    failure_counts.get(1, 0)
]):
    plt.text(i, value + 100, str(value), ha="center")

plt.tight_layout()

# Save the chart
plt.savefig("machine_failure_distribution.png")

# Save the chart
plt.savefig("machine_failure_distribution.png")

# Display the chart
plt.show()