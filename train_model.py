
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

# Load dataset
df = pd.read_csv("data/raw/ai4i2020.csv")

# Remove unnecessary identification and failure-mode columns
df = df.drop(columns=[
    "UDI", "Product ID", "TWF", "HDF",
    "PWF", "OSF", "RNF"
])

# Separate input features and target
X = df.drop(columns=["Machine failure"])
y = df["Machine failure"]

# Convert categorical Type column into numerical columns
X = pd.get_dummies(X, columns=["Type"], dtype=int)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Display results
print("CONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))

print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))
import joblib
import os

os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/random_forest_model.pkl")

print("Model saved successfully!")