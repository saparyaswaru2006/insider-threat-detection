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

OUTPUT_FILE = "data/ablation_common_results.csv"

# ============================================================
# START
# ============================================================

print("=" * 60)
print("FAIR ABLATION STUDY — COMMON USER-DAY POPULATION")
print("=" * 60)

# ============================================================
# LOAD r4.2 LABELS
# ============================================================

print("\nLoading CERT r4.2 insider labels...")

labels = pd.read_csv(LABEL_FILE)

labels = labels[
    labels["dataset"].astype(str) == "4.2"
].copy()

insider_users = set(
    labels["user"].astype(str)
)

print("r4.2 insider users:", len(insider_users))

# ============================================================
# LOAD ISOLATION FOREST
# ============================================================

print("\nLoading Isolation Forest results...")

if_df = pd.read_csv(IF_FILE)

if_df["day"] = pd.to_datetime(if_df["day"])
if_df["user"] = if_df["user"].astype(str)

if_df = if_df[
    [
        "user",
        "day",
        "isolation_forest_score",
        "isolation_forest_prediction"
    ]
].copy()

print("IF rows:", len(if_df))

# ============================================================
# LOAD LSTM
# ============================================================

print("\nLoading LSTM results...")

lstm_df = pd.read_csv(LSTM_FILE)

lstm_df["day"] = pd.to_datetime(lstm_df["day"])
lstm_df["user"] = lstm_df["user"].astype(str)

lstm_df = lstm_df[
    [
        "user",
        "day",
        "lstm_reconstruction_error",
        "lstm_anomaly_score"
    ]
].copy()

print("LSTM rows:", len(lstm_df))

# ============================================================
# LOAD ENSEMBLE
# ============================================================

print("\nLoading Ensemble results...")

ensemble_df = pd.read_csv(ENSEMBLE_FILE)

ensemble_df["day"] = pd.to_datetime(
    ensemble_df["day"]
)

ensemble_df["user"] = ensemble_df["user"].astype(str)

ensemble_df = ensemble_df[
    [
        "user",
        "day",
        "ensemble_score",
        "ensemble_alert"
    ]
].copy()

print("Ensemble rows:", len(ensemble_df))

# ============================================================
# CREATE COMMON POPULATION
# ============================================================

print("\nFinding common user-days...")

common = pd.merge(
    if_df,
    lstm_df,
    on=["user", "day"],
    how="inner"
)

common = pd.merge(
    common,
    ensemble_df,
    on=["user", "day"],
    how="inner"
)

print(
    "Common user-day population:",
    len(common)
)

# ============================================================
# GROUND TRUTH
# ============================================================

common["ground_truth"] = (
    common["user"].isin(insider_users)
).astype(int)

print(
    "Insider-user-labelled rows:",
    common["ground_truth"].sum()
)

# ============================================================
# ISOLATION FOREST PREDICTION
# ============================================================

common["if_prediction"] = (
    common["isolation_forest_prediction"]
)

# ============================================================
# LSTM PREDICTION
# ============================================================

# Flag the top 5% of LSTM scores
lstm_threshold = common[
    "lstm_anomaly_score"
].quantile(0.95)

common["lstm_prediction"] = (
    common["lstm_anomaly_score"]
    >= lstm_threshold
).astype(int)

print(
    "\nLSTM threshold:",
    round(lstm_threshold, 6)
)

# ============================================================
# ENSEMBLE PREDICTION
# ============================================================

# Use the existing ensemble 5% alert flag
common["ensemble_prediction"] = (
    common["ensemble_alert"]
)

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

        "labelled_insider_user_days": int(
            np.sum(y_true)
        )
    }


# ============================================================
# CALCULATE RESULTS
# ============================================================

print("\nCalculating metrics...")

if_metrics = calculate_metrics(
    common["ground_truth"],
    common["if_prediction"]
)

lstm_metrics = calculate_metrics(
    common["ground_truth"],
    common["lstm_prediction"]
)

ensemble_metrics = calculate_metrics(
    common["ground_truth"],
    common["ensemble_prediction"]
)

# ============================================================
# COMPARISON TABLE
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
print("FAIR ABLATION STUDY COMPLETE")
print("=" * 60)

print("\nCommon evaluation rows:", len(common))

print(
    "Labelled insider-user rows:",
    common["ground_truth"].sum()
)

print("\nComparison:")

print(
    results.to_string(index=False)
)

print("\nResults saved to:")
print(OUTPUT_FILE)