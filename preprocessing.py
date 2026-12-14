import pandas as pd

# Load dataset
df = pd.read_csv("data/raw/ai4i2020.csv")

# Remove unnecessary identification columns
df = df.drop(columns=["UDI", "Product ID"])

# Separate input features and target
X = df.drop(columns=[
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
])

y = df["Machine failure"]

# Display information
print("Input features:")
print(X.columns.tolist())

print("\nTarget variable:")
print(y.name)

print("\nInput data shape:", X.shape)
print("Target data shape:", y.shape)

print("\nPreprocessing completed successfully!")