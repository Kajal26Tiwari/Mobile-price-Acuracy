# Import libraries
import pandas as pd
import streamlit as st
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load data
train = pd.read_csv("train (1).csv")
test = pd.read_csv("test.csv")

# Explore data
print("Training Data Shape:", train.shape)
print("Test Data Shape:", test.shape)
print(train.head())

# Separate features (X) and target (y)
X = train.drop("price_range", axis=1)
y = train["price_range"]

# 🧩 Drop 'id' column from test data (to match training features)
if "id" in test.columns:
    test = test.drop("id", axis=1)

# Split the training data for validation
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
test_scaled = scaler.transform(test)

# Build Random Forest Classifier
rf = RandomForestClassifier(n_estimators=150, random_state=42)
rf.fit(X_train_scaled, y_train)

# Validation predictions
y_pred = rf.predict(X_val_scaled)

# Evaluation
print("✅ Model Accuracy:", accuracy_score(y_val, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_val, y_pred))
print("\nClassification Report:\n", classification_report(y_val, y_pred))

# Predict on test data
test_predictions = rf.predict(test_scaled)

# Save submission file
submission = pd.DataFrame({
    "id": pd.read_csv("test.csv")["id"],  # Reuse original IDs
    "price_range": test_predictions
})

submission.to_csv("submission.csv", index=False)
print("\n📁 Submission file 'submission.csv' created successfully!")
