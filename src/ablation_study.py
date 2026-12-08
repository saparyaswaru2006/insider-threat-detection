import pandas as pd
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

# ============================================================
# CONFIGURATION
# ============================================================

LABEL_FILE = r"D:\CERT_Dataset\insiders.csv"

IF_FILE = "data/isolation_forest_daily_results.csv"
LSTM_FILE = "data/lstm_anomaly_results.csv"
ENSEMBLE_FILE = "data/ensemble_results.csv"

OUTPUT_FILE = "data/ablation_results.csv"

# ============================================================
# START
# ============================================================

print("=" * 60)
print("ABLATION STUDY")
print("=" * 60)

# ============================================================
# LOAD LABELS
# ============================================================

print("\nLoading CERT insider labels...")

labels = pd.read_csv(LABEL_FILE)

# Keep only CERT r4.2
labels = labels[
    labels["dataset"].astype(str) == "4.2"
].copy()

insider_users = set(labels["user"].astype(str))

print("r4.2 insider users:", len(insider_users))

# ============================================================
# FUNCTION TO CREATE DAILY GROUND-TRUTH LABEL
# ============================================================

def add_ground_truth(df):

    df = df.copy()

    df["user"] = df["user"].astype(str)

    df["ground_truth"] = (
        df["user"].isin(insider_users)
    ).astype(int)

    return df


# ============================================================
# LOAD ISOLATION FOREST
# ============================================================

print("\nLoading Isolation Forest results...")

if_df = pd.read_csv(IF_FILE)

if_df["day"] = pd.to_datetime(if_df["day"])

if_df = add_ground_truth(if_df)

# Existing IF prediction
if_df["if_prediction"] = (
    if_df["isolation_forest_prediction"]
)

print("IF rows:", len(if_df))

# ============================================================
# LOAD LSTM
# ============================================================

print("\nLoading LSTM results...")

lstm_df = pd.read_csv(LSTM_FILE)

lstm_df["day"] = pd.to_datetime(lstm_df["day"])

lstm_df = add_ground_truth(lstm_df)

# Top 5% LSTM scores
lstm_threshold = lstm_df[
    "lstm_anomaly_score"
].quantile(0.95)

lstm_df["lstm_prediction"] = (
    lstm_df["lstm_anomaly_score"]
    >= lstm_threshold
).astype(int)

print("LSTM rows:", len(lstm_df))

print(
    "LSTM threshold:",
    round(lstm_threshold, 6)
)

# ============================================================
# LOAD ENSEMBLE
# ============================================================

print("\nLoading ensemble results...")

ensemble_df = pd.read_csv(ENSEMBLE_FILE)

ensemble_df["day"] = pd.to_datetime(
    ensemble_df["day"]
)

ensemble_df = add_ground_truth(
    ensemble_df
)

ensemble_df["ensemble_prediction"] = (
    ensemble_df["ensemble_alert"]
)

print("Ensemble rows:", len(ensemble_df))

# ============================================================
# METRIC FUNCTION
# ============================================================

def calculate_metrics(y_true, y_pred):

    return {
        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "f1": f1_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "predicted_alerts": int(
            np.sum(y_pred)
        ),

        "actual_insider_days": int(
            np.sum(y_true)
        )
    }


# ============================================================
# ISOLATION FOREST METRICS
# ============================================================

print("\nCalculating Isolation Forest metrics...")

if_metrics = calculate_metrics(
    if_df["ground_truth"],
    if_df["if_prediction"]
)

# ============================================================
# LSTM METRICS
# ============================================================

print("Calculating LSTM metrics...")

lstm_metrics = calculate_metrics(
    lstm_df["ground_truth"],
    lstm_df["lstm_prediction"]
)

# ============================================================
# ENSEMBLE METRICS
# ============================================================

print("Calculating ensemble metrics...")

ensemble_metrics = calculate_metrics(
    ensemble_df["ground_truth"],
    ensemble_df["ensemble_prediction"]
)

# ============================================================
# CREATE COMPARISON TABLE
# ============================================================

results = pd.DataFrame([
    {
        "model": "Isolation Forest",
        **if_metrics
    },
    {
        "model": "LSTM Autoencoder",
        **lstm_metrics
    },
    {
        "model": "Weighted Ensemble",
        **ensemble_metrics
    }
])

# ============================================================
# SAVE
# ============================================================

results.to_csv(
    OUTPUT_FILE,
    index=False
)

# ============================================================
# DISPLAY
# ============================================================

print("\n" + "=" * 60)
print("ABLATION STUDY COMPLETE")
print("=" * 60)

print("\nComparison:")

print(
    results.to_string(index=False)
)

print("\nResults saved to:")
print(OUTPUT_FILE)