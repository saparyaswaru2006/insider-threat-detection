import pandas as pd
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================

IF_FILE = "data/isolation_forest_daily_results.csv"
LSTM_FILE = "data/lstm_anomaly_results.csv"

OUTPUT_FILE = "data/ensemble_results.csv"

IF_WEIGHT = 0.50
LSTM_WEIGHT = 0.50

# ============================================================
# START
# ============================================================

print("=" * 60)
print("MODEL 3 — WEIGHTED ENSEMBLE SCORING")
print("=" * 60)

# ============================================================
# LOAD ISOLATION FOREST RESULTS
# ============================================================

print("\nLoading Isolation Forest results...")

if_df = pd.read_csv(IF_FILE)

if_df["day"] = pd.to_datetime(if_df["day"])

print("Isolation Forest shape:", if_df.shape)

# ============================================================
# LOAD LSTM RESULTS
# ============================================================

print("\nLoading LSTM results...")

lstm_df = pd.read_csv(LSTM_FILE)

lstm_df["day"] = pd.to_datetime(lstm_df["day"])

print("LSTM shape:", lstm_df.shape)

# ============================================================
# KEEP REQUIRED COLUMNS
# ============================================================

if_df = if_df[
    [
        "user",
        "day",
        "isolation_forest_score",
        "isolation_forest_prediction"
    ]
].copy()

lstm_df = lstm_df[
    [
        "user",
        "day",
        "lstm_reconstruction_error",
        "lstm_anomaly_score"
    ]
].copy()

# ============================================================
# NORMALIZE ISOLATION FOREST SCORE
# ============================================================

print("\nNormalizing Isolation Forest scores...")

if_min = if_df["isolation_forest_score"].min()
if_max = if_df["isolation_forest_score"].max()

if_df["if_anomaly_score"] = (
    (if_df["isolation_forest_score"] - if_min)
    / (if_max - if_min)
)

# ============================================================
# MERGE
# ============================================================

print("\nAligning Isolation Forest and LSTM results...")

ensemble = pd.merge(
    if_df,
    lstm_df,
    on=["user", "day"],
    how="inner"
)

print("Merged shape:", ensemble.shape)

# ============================================================
# CHECK ALIGNMENT
# ============================================================

print("\nChecking score alignment...")

print(
    "Unique users:",
    ensemble["user"].nunique()
)

print(
    "Unique days:",
    ensemble["day"].nunique()
)

print(
    "Missing IF scores:",
    ensemble["if_anomaly_score"].isna().sum()
)

print(
    "Missing LSTM scores:",
    ensemble["lstm_anomaly_score"].isna().sum()
)

# ============================================================
# WEIGHTED ENSEMBLE
# ============================================================

print("\nCalculating weighted ensemble score...")

ensemble["ensemble_score"] = (
    IF_WEIGHT * ensemble["if_anomaly_score"]
    +
    LSTM_WEIGHT * ensemble["lstm_anomaly_score"]
)

# ============================================================
# ENSEMBLE RANK
# ============================================================

ensemble = ensemble.sort_values(
    "ensemble_score",
    ascending=False
).reset_index(drop=True)

ensemble["ensemble_rank"] = (
    np.arange(len(ensemble)) + 1
)

# ============================================================
# ENSEMBLE ALERT FLAG
# ============================================================

# Top 5% of ensemble scores are flagged.
threshold = ensemble["ensemble_score"].quantile(0.95)

ensemble["ensemble_alert"] = (
    ensemble["ensemble_score"] >= threshold
).astype(int)

# ============================================================
# SAVE
# ============================================================

ensemble.to_csv(
    OUTPUT_FILE,
    index=False
)

# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 60)
print("WEIGHTED ENSEMBLE COMPLETE")
print("=" * 60)

print("\nIsolation Forest weight:", IF_WEIGHT)
print("LSTM weight:", LSTM_WEIGHT)

print("\nRows in ensemble:", len(ensemble))

print(
    "Ensemble alert threshold:",
    round(threshold, 6)
)

print(
    "Ensemble alerts:",
    ensemble["ensemble_alert"].sum()
)

print(
    "Alert percentage:",
    round(
        ensemble["ensemble_alert"].mean() * 100,
        2
    ),
    "%"
)

print("\nResults saved to:")
print(OUTPUT_FILE)

print("\nTop 10 ensemble alerts:")

print(
    ensemble[
        [
            "user",
            "day",
            "if_anomaly_score",
            "lstm_anomaly_score",
            "ensemble_score",
            "ensemble_alert",
            "ensemble_rank"
        ]
    ].head(10).to_string(index=False)
)