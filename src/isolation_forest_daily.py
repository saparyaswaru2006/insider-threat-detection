import pandas as pd
import numpy as np
import os

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


# ============================================================
# MODEL 1 — ISOLATION FOREST
# CERT r4.2 DAILY BEHAVIOURAL MODEL
# ============================================================

INPUT_PATH = r"data\peer_normalized_features.csv"
OUTPUT_PATH = r"data\isolation_forest_daily_results.csv"


print("=" * 60)
print("MODEL 1 — ISOLATION FOREST")
print("=" * 60)


# ------------------------------------------------------------
# 1. Load feature dataset
# ------------------------------------------------------------

print("\nLoading peer-normalized daily features...")

df = pd.read_csv(INPUT_PATH)

print("Input shape:", df.shape)


# ------------------------------------------------------------
# 2. Define ML features
# ------------------------------------------------------------

# Keep identifiers separate.
identifier_columns = ["user", "day"]

feature_columns = [
    column
    for column in df.columns
    if column not in identifier_columns
]

X = df[feature_columns].copy()

print("\nNumber of ML features:", len(feature_columns))


# ------------------------------------------------------------
# 3. Check data quality
# ------------------------------------------------------------

print("\nMissing values:", X.isnull().sum().sum())
print(
    "Infinite values:",
    np.isinf(X.to_numpy()).sum()
)


# ------------------------------------------------------------
# 4. Standardize features
# ------------------------------------------------------------

print("\nStandardizing features...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("Scaled shape:", X_scaled.shape)


# ------------------------------------------------------------
# 5. Train Isolation Forest
# ------------------------------------------------------------

print("\nTraining Isolation Forest...")

model = IsolationForest(
    n_estimators=300,
    contamination=0.05,
    random_state=42,
    n_jobs=-1
)

model.fit(X_scaled)

print("Isolation Forest training complete.")


# ------------------------------------------------------------
# 6. Generate predictions
# ------------------------------------------------------------

print("\nGenerating anomaly predictions...")

predictions = model.predict(X_scaled)

decision_scores = model.decision_function(X_scaled)


# ------------------------------------------------------------
# 7. Convert score into anomaly score
# ------------------------------------------------------------
#
# Isolation Forest:
#
#   higher decision score = more normal
#   lower decision score  = more anomalous
#
# We invert the score so:
#
#   higher anomaly score = more suspicious
#
# This makes the score easier to combine with
# the future LSTM anomaly score.
# ------------------------------------------------------------

anomaly_scores = -decision_scores


# ------------------------------------------------------------
# 8. Create results
# ------------------------------------------------------------

results = df[
    identifier_columns
].copy()

results["isolation_forest_score"] = anomaly_scores

results["isolation_forest_prediction"] = (
    predictions == -1
).astype(int)


# ------------------------------------------------------------
# 9. Add simple risk ranking
# ------------------------------------------------------------

results["if_rank"] = (
    results["isolation_forest_score"]
    .rank(
        ascending=False,
        method="first"
    )
    .astype(int)
)


# ------------------------------------------------------------
# 10. Sort most suspicious users/days first
# ------------------------------------------------------------

results = results.sort_values(
    "isolation_forest_score",
    ascending=False
).reset_index(drop=True)


# ------------------------------------------------------------
# 11. Save results
# ------------------------------------------------------------

os.makedirs("data", exist_ok=True)

results.to_csv(
    OUTPUT_PATH,
    index=False
)


# ------------------------------------------------------------
# 12. Display summary
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("ISOLATION FOREST COMPLETE")
print("=" * 60)

print("\nRows analysed:", len(results))

print(
    "Predicted anomalies:",
    results["isolation_forest_prediction"].sum()
)

print(
    "Anomaly percentage:",
    round(
        results["isolation_forest_prediction"].mean() * 100,
        2
    ),
    "%"
)

print("\nResults saved to:")
print(OUTPUT_PATH)

print("\nTop 10 suspicious user-days:")

print(
    results.head(10).to_string(
        index=False
    )
)