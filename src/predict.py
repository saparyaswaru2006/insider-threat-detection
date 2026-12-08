import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

# Load processed feature data
original = pd.read_csv("data/processed_features.csv")
behavior = pd.read_csv("data/user_behavior_features.csv")

print("Original features:", original.shape)
print("Behavioral features:", behavior.shape)
# Combine original and behavioral features
combined = original.merge(
    behavior,
    on="user",
    how="inner"
)

print("Combined features:", combined.shape)
print("Missing values:", combined.isnull().sum().sum())
# Separate user IDs from ML features
user_ids = combined["user"]

X = combined.drop(columns=["user"])

print("ML feature matrix:", X.shape)
# Standardize the 36 ML features
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("Features scaled successfully!")
print("Scaled feature matrix:", X_scaled.shape)
# Train the Improved Isolation Forest
model = IsolationForest(
    n_estimators=300,
    contamination=0.05,
    random_state=42
)

model.fit(X_scaled)

print("Improved Isolation Forest trained successfully!")
# Generate predictions and anomaly scores
predictions = model.predict(X_scaled)
anomaly_scores = model.decision_function(X_scaled)

print("Predictions generated successfully!")
print("Total users:", len(predictions))
print("Predicted anomalies:", (predictions == -1).sum())
# Create prediction results table
results = pd.DataFrame({
    "user": user_ids,
    "anomaly_score": anomaly_scores,
    "predicted_insider": (predictions == -1).astype(int)
})

print("Prediction results created successfully!")
print("\nPreview:")
print(results.head())
# Assign risk levels based on anomaly score
def assign_risk(score):
    if score < -0.10:
        return "High Risk"
    elif score < 0:
        return "Medium Risk"
    else:
        return "Low Risk"


results["risk_level"] = results["anomaly_score"].apply(assign_risk)

print("Risk levels assigned successfully!")
print("\nRisk level distribution:")
print(results["risk_level"].value_counts())

print("\nTop 10 highest-risk users:")
print(
    results.sort_values("anomaly_score")
    .head(10)
    .to_string(index=False)
)
# Save final prediction results
results.to_csv(
    "data/prediction_results.csv",
    index=False
)

print("\nFinal prediction results saved successfully!")
print("Saved as: data/prediction_results.csv")
# Verify the saved prediction file
saved_results = pd.read_csv(
    "data/prediction_results.csv"
)

print("\nSaved prediction file verified!")
print("Shape:", saved_results.shape)
print("Columns:", saved_results.columns.tolist())