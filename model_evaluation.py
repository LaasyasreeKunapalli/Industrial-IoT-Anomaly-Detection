
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/raw/ai4i2020.csv")

# Remove unnecessary columns
df = df.drop(columns=[
    "UDI", "Product ID", "TWF",
    "HDF", "PWF", "OSF", "RNF"
])

# Separate features and target
X = df.drop(columns=["Machine failure"])
y = df["Machine failure"]

# Encode machine type
X = pd.get_dummies(X, columns=["Type"], dtype=int)

# Split the data in the same way as training
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load saved model
model = joblib.load("models/random_forest_model.pkl")

# Make predictions
y_prob = model.predict_proba(X_test)[:, 1]
threshold = 0.30
y_pred = (y_prob >= threshold).astype(int)

# Display evaluation results
print("CONFUSION MATRIX:")
print(confusion_matrix(y_test, y_pred))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred, zero_division=0))

# Create confusion matrix image
display = ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
plt.title("Random Forest - Confusion Matrix")
plt.savefig("reports/figures/confusion_matrix.png")
plt.show()

print("\nEvaluation completed successfully!")
