import pandas as pd
import numpy as np
import os

# ============================================================
# PEER-GROUP NORMALISATION
# CERT r4.2
# ============================================================

INPUT_PATH = r"data\daily_features.csv"
OUTPUT_PATH = r"data\peer_normalized_features.csv"

print("=" * 60)
print("PEER-GROUP NORMALISATION")
print("=" * 60)


# ------------------------------------------------------------
# 1. Load daily feature dataset
# ------------------------------------------------------------

print("\nLoading daily features...")

df = pd.read_csv(INPUT_PATH)

print("Input shape:", df.shape)


# ------------------------------------------------------------
# 2. Define behavioral features
# ------------------------------------------------------------

feature_columns = [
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

print("\nNumber of behavioral features:", len(feature_columns))


# ------------------------------------------------------------
# 3. Convert date column
# ------------------------------------------------------------

df["day"] = pd.to_datetime(df["day"])


# ------------------------------------------------------------
# 4. Peer-group normalisation
# ------------------------------------------------------------
#
# For every day:
#
#   normalized_value =
#       (user_value - peer_mean) / peer_std
#
# The peer group consists of users represented
# in the daily dataset for that day.
#
# If all users have the same value for a feature,
# the standard deviation is zero. In that case,
# the normalized value is set to 0.
# ------------------------------------------------------------

print("\nCalculating peer-group statistics...")

for feature in feature_columns:

    print("Normalizing:", feature)

    peer_mean = df.groupby("day")[feature].transform("mean")
    peer_std = df.groupby("day")[feature].transform("std")

    normalized = (df[feature] - peer_mean) / peer_std

    normalized = normalized.replace(
        [np.inf, -np.inf],
        np.nan
    )

    normalized = normalized.fillna(0)

    df[feature + "_peer_z"] = normalized


# ------------------------------------------------------------
# 5. Check normalized features
# ------------------------------------------------------------

normalized_columns = [
    feature + "_peer_z"
    for feature in feature_columns
]

print("\nNormalized features created:", len(normalized_columns))


# ------------------------------------------------------------
# 6. Check missing and infinite values
# ------------------------------------------------------------

missing_values = df.isnull().sum().sum()

infinite_values = np.isinf(
    df[normalized_columns].to_numpy()
).sum()

print("\nMissing values:", missing_values)
print("Infinite normalized values:", infinite_values)


# ------------------------------------------------------------
# 7. Sort data
# ------------------------------------------------------------

df = df.sort_values(
    ["user", "day"]
).reset_index(drop=True)


# ------------------------------------------------------------
# 8. Save
# ------------------------------------------------------------

os.makedirs("data", exist_ok=True)

df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ------------------------------------------------------------
# 9. Final information
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("PEER-GROUP NORMALISATION COMPLETE")
print("=" * 60)

print("\nFinal shape:", df.shape)

print("Users:", df["user"].nunique())

print("Days:", df["day"].nunique())

print("Total columns:", len(df.columns))

print("\nNormalized columns:")
for column in normalized_columns:
    print(" -", column)

print("\nSaved to:")
print(OUTPUT_PATH)

print("\nFirst 5 normalized rows:")
print(
    df[
        ["user", "day"] +
        normalized_columns[:3]
    ].head()
)