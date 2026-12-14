import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/raw/ai4i2020.csv")

# Select machine sensor readings
sensor_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

# Create histograms
df[sensor_columns].hist(figsize=(12, 8), bins=30)

plt.suptitle("Distribution of Industrial Machine Sensor Readings")

plt.tight_layout()

# Save the graph
plt.savefig(
    "reports/figures/sensor_readings_distribution.png"
)

plt.show()