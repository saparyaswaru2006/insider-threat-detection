import pandas as pd
import numpy as np

IF_FILE = "data/personalized_if_results.csv"
LSTM_FILE = "data/lstm_anomaly_results.csv"
OUTPUT_FILE = "data/personalized_ensemble_results.csv"

IF_WEIGHT = 0.50
LSTM_WEIGHT = 0.50

print("=" * 60)
print("PERSONALIZED WEIGHTED ENSEMBLE")
print("=" * 60)

# ---------------------------------------------------------
# 1. Load personalized Isolation Forest results
# ---------------------------------------------------------
print("\nLoading personalized Isolation Forest results...")

if_df = pd.read_csv(IF_FILE)

if_df["day"] = pd.to_datetime(if_df["day"])
if_df["user"] = if_df["user"].astype(str)

if_df = if_df[
    [
        "user",
        "day",
        "personalized_if_score",
        "personalized_if_prediction"
    ]
].copy()

print("IF rows:", len(if_df))

# ---------------------------------------------------------
# 2. Load LSTM results
# ---------------------------------------------------------
print("\nLoading LSTM results...")

lstm_df = pd.read_csv(LSTM_FILE)

lstm_df["day"] = pd.to_datetime(lstm_df["day"])
lstm_df["user"] = lstm_df["user"].astype(str)

lstm_df = lstm_df[
    [
        "user",
        "day",
        "lstm_anomaly_score",
        "lstm_reconstruction_error"
    ]
].copy()

print("LSTM rows:", len(lstm_df))

# ---------------------------------------------------------
# 3. Normalize personalized IF score
# ---------------------------------------------------------
print("\nNormalizing Isolation Forest scores...")

if_min = if_df["personalized_if_score"].min()
if_max = if_df["personalized_if_score"].max()

if_df["personalized_if_normalized"] = (
    (if_df["personalized_if_score"] - if_min)
    / (if_max - if_min)
)

print(
    "IF score range:",
    round(if_min, 6),
    "to",
    round(if_max, 6)
)

# ---------------------------------------------------------
# 4. Merge IF and LSTM
# ---------------------------------------------------------
print("\nMerging models...")

merged = pd.merge(
    if_df,
    lstm_df,
    on=["user", "day"],
    how="inner"
)

print("Common user-day rows:", len(merged))

# ---------------------------------------------------------
# 5. Calculate weighted ensemble
# ---------------------------------------------------------
print("\nCalculating weighted ensemble...")

merged["ensemble_score"] = (
    IF_WEIGHT * merged["personalized_if_normalized"]
    + LSTM_WEIGHT * merged["lstm_anomaly_score"]
)

# ---------------------------------------------------------
# 6. Set alert threshold
# ---------------------------------------------------------
# Initial threshold = top 5% of ensemble scores.
threshold = merged["ensemble_score"].quantile(0.95)

merged["ensemble_alert"] = (
    merged["ensemble_score"] >= threshold
).astype(int)

print("IF weight:", IF_WEIGHT)
print("LSTM weight:", LSTM_WEIGHT)
print("Alert threshold:", round(threshold, 6))

print(
    "Alerts:",
    int(merged["ensemble_alert"].sum())
)

print(
    "Alert percentage:",
    round(
        merged["ensemble_alert"].mean() * 100,
        2
    ),
    "%"
)

# ---------------------------------------------------------
# 7. Rank alerts
# ---------------------------------------------------------
merged["rank"] = (
    merged["ensemble_score"]
    .rank(
        ascending=False,
        method="first"
    )
    .astype(int)
)

merged = merged.sort_values(
    "ensemble_score",
    ascending=False
).reset_index(drop=True)

# ---------------------------------------------------------
# 8. Save results
# ---------------------------------------------------------
merged.to_csv(
    OUTPUT_FILE,
    index=False
)

# ---------------------------------------------------------
# 9. Display top alerts
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("PERSONALIZED ENSEMBLE COMPLETE")
print("=" * 60)

print("\nTop 10 ensemble alerts:")

print(
    merged[
        [
            "user",
            "day",
            "personalized_if_normalized",
            "lstm_anomaly_score",
            "ensemble_score",
            "ensemble_alert",
            "rank"
        ]
    ].head(10).to_string(index=False)
)

print("\nResults saved to:")
print(OUTPUT_FILE)