import pandas as pd

# Load the industrial IoT dataset
df = pd.read_csv("data/raw/ai4i2020.csv")

# Display the first 5 rows
print(df.head())

# Display dataset information
print("\nDataset Information:")
print(df.info())

# Display number of rows and columns
print("\nDataset Shape:")
print(df.shape)