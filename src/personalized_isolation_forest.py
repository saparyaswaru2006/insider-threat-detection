import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest


INPUT_FILE = "data/personalized_baseline_features.csv"
PEER_FILE = "data/peer_normalized_features.csv"
OUTPUT_FILE = "data/personalized_if_results.csv"


print("=" * 60)
print("PERSONALIZED ISOLATION FOREST")
print("=" * 60)


# ---------------------------------------------------------
# 1. Load personalized baseline features
# ---------------------------------------------------------

print("\nLoading personalized baseline features...")

df = pd.read_csv(INPUT_FILE)

df["day"] = pd.to_datetime(df["day"])
df["user"] = df["user"].astype(str)

print("Personalized data shape:", df.shape)


# ---------------------------------------------------------
# 2. Load peer-normalized features
# ---------------------------------------------------------

print("\nLoading peer-normalized features...")

peer = pd.read_csv(PEER_FILE)

peer["day"] = pd.to_datetime(peer["day"])
peer["user"] = peer["user"].astype(str)

print("Peer data shape:", peer.shape)


# ---------------------------------------------------------
# 3. Select peer z-score features
# ---------------------------------------------------------

peer_z_features = [
    col for col in peer.columns
    if col.endswith("_peer_z")
]

peer_small = peer[
    ["user", "day"] + peer_z_features
].copy()

print("Peer z-score features:", len(peer_z_features))


# ---------------------------------------------------------
# 4. Merge personalized + peer features
# ---------------------------------------------------------

print("\nMerging feature sets...")

df = pd.merge(
    df,
    peer_small,
    on=["user", "day"],
    how="left"
)

print("Merged shape:", df.shape)


# ---------------------------------------------------------
# 5. Select personalized z-score features
# ---------------------------------------------------------

personal_z_features = [
    col for col in df.columns
    if col.endswith("_personal_z")
]

print(
    "Personalized z-score features:",
    len(personal_z_features)
)


# ---------------------------------------------------------
# 6. Select original daily behavioral features
# ---------------------------------------------------------

daily_features = [
    "total_logons",
    "unique_pcs",
    "after_hours_logons",
    "weekend_logons",
    "file_events",
    "unique_files",
    "email_events",
    "unique_email_recipients",
    "http_events",
    "unique_websites",
    "device_events",
    "unique_device_pcs"
]


# ---------------------------------------------------------
# 7. Combine all ML features
# ---------------------------------------------------------

feature_columns = (
    daily_features
    + peer_z_features
    + personal_z_features
)

print("\nTotal ML features:", len(feature_columns))


X = df[feature_columns].copy()

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

X = X.fillna(0)


# ---------------------------------------------------------
# 8. Verify data
# ---------------------------------------------------------

print("\nChecking data...")

print("Missing values:", X.isna().sum().sum())

print(
    "Infinite values:",
    np.isinf(X.to_numpy()).sum()
)


# ---------------------------------------------------------
# 9. Standardize
# ---------------------------------------------------------

print("\nStandardizing features...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("Scaled shape:", X_scaled.shape)


# ---------------------------------------------------------
# 10. Train Isolation Forest
# ---------------------------------------------------------

print("\nTraining personalized Isolation Forest...")

model = IsolationForest(
    n_estimators=300,
    contamination=0.05,
    random_state=42,
    n_jobs=-1
)

model.fit(X_scaled)


# ---------------------------------------------------------
# 11. Generate anomaly scores
# ---------------------------------------------------------

print("\nGenerating anomaly scores...")

decision_scores = model.decision_function(X_scaled)

# Higher value = more suspicious
anomaly_scores = -decision_scores

predictions = model.predict(X_scaled)

# Convert:
# -1 = anomaly
#  1 = normal
anomaly_predictions = (predictions == -1).astype(int)


# ---------------------------------------------------------
# 12. Create results
# ---------------------------------------------------------

results = df[
    ["user", "day"]
].copy()

results["personalized_if_score"] = anomaly_scores

results["personalized_if_prediction"] = anomaly_predictions


# ---------------------------------------------------------
# 13. Risk ranking
# ---------------------------------------------------------

results["rank"] = (
    results["personalized_if_score"]
    .rank(
        ascending=False,
        method="first"
    )
    .astype(int)
)

results = results.sort_values(
    "personalized_if_score",
    ascending=False
).reset_index(drop=True)


# ---------------------------------------------------------
# 14. Save results
# ---------------------------------------------------------

results.to_csv(
    OUTPUT_FILE,
    index=False
)


# ---------------------------------------------------------
# 15. Final verification
# ---------------------------------------------------------

print("\n" + "=" * 60)
print("PERSONALIZED ISOLATION FOREST COMPLETE")
print("=" * 60)

print("\nRows:", len(results))

print(
    "Predicted anomalies:",
    int(results["personalized_if_prediction"].sum())
)

print(
    "Anomaly percentage:",
    round(
        results["personalized_if_prediction"].mean() * 100,
        2
    ),
    "%"
)

print("\nTop 10 most anomalous user-days:")

print(
    results.head(10).to_string(index=False)
)

print("\nResults saved to:")
print(OUTPUT_FILE)
