import pandas as pd

# Load dataset
df = pd.read_csv("data/raw/ai4i2020.csv")

# Display all column names
print("COLUMN NAMES:")
print(df.columns.tolist())

# Check missing values  
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Display basic statistics
print("\nDATASET STATISTICS:")
print(df.describe())

# Check machine failure distribution
print("\nMACHINE FAILURE DISTRIBUTION:")

print(df["Machine failure"].value_counts())