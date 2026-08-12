# Fraud Detection in Credit Card Transactions

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Generate Synthetic Dataset
np.random.seed(42)

n = 2000

transaction_amount = np.random.randint(1, 5000, n)
transaction_time = np.random.randint(0, 24, n)          # Hour of the day
location_change = np.random.randint(0, 2, n)            # 0 = No, 1 = Yes
international = np.random.randint(0, 2, n)              # 0 = No, 1 = Yes
previous_fraud = np.random.randint(0, 2, n)             # 0 = No, 1 = Yes
transactions_today = np.random.randint(1, 20, n)

# Create Fraud Target
fraud = (
    ((transaction_amount > 3000) & (international == 1)) |
    (location_change == 1) |
    ((transactions_today > 10) & (previous_fraud == 1))
).astype(int)

# Create DataFrame
df = pd.DataFrame({
    "Transaction_Amount": transaction_amount,
    "Transaction_Time": transaction_time,
    "Location_Change": location_change,
    "International": international,
    "Previous_Fraud": previous_fraud,
    "Transactions_Today": transactions_today,
    "Fraud": fraud
})

# Features and Target
X = df.drop("Fraud", axis=1)
y = df["Fraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Model Evaluation
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Predict New Transaction
new_transaction = pd.DataFrame({
    "Transaction_Amount": [4200],
    "Transaction_Time": [2],       # 2 AM
    "Location_Change": [1],
    "International": [1],
    "Previous_Fraud": [0],
    "Transactions_Today": [12]
})

prediction = model.predict(new_transaction)

print("\nPrediction:")
if prediction[0] == 1:
    print("🚨  Fraudulent Transaction Detected!")
else:
    print("✅  Legitimate Transaction")