import pandas as pd
import numpy as np

# ==============================
# Paths
# ==============================
LOGON_FILE = r"D:\CERT_Dataset\r4.2\r4.2\logon.csv"

OUTPUT_FILE = "data/user_behavior_features.csv"


# ==============================
# Load logon data
# ==============================
print("Loading logon data...")

logon = pd.read_csv(LOGON_FILE)

logon["date"] = pd.to_datetime(
    logon["date"],
    errors="coerce"
)

print("Logon records:", len(logon))
print("Users:", logon["user"].nunique())


# ==============================
# Create time-based features
# ==============================

logon["hour"] = logon["date"].dt.hour
logon["weekday"] = logon["date"].dt.weekday

logon["after_hours"] = (
    (logon["hour"] < 7) |
    (logon["hour"] >= 19)
).astype(int)

logon["weekend"] = (
    logon["weekday"] >= 5
).astype(int)


# ==============================
# Aggregate behavior per user
# ==============================

behavior = logon.groupby("user").agg(
    total_logons=("user", "size"),
    unique_pcs=("pc", "nunique"),
    unique_days=("date", lambda x: x.dt.date.nunique()),
    after_hours_logons=("after_hours", "sum"),
    weekend_logons=("weekend", "sum")
).reset_index()


# ==============================
# Calculate behavioral rates
# ==============================

behavior["logons_per_day"] = (
    behavior["total_logons"] /
    behavior["unique_days"].clip(lower=1)
)

behavior["after_hours_rate"] = (
    behavior["after_hours_logons"] /
    behavior["total_logons"].clip(lower=1)
)

behavior["weekend_rate"] = (
    behavior["weekend_logons"] /
    behavior["total_logons"].clip(lower=1)
)

behavior["pcs_per_day"] = (
    behavior["unique_pcs"] /
    behavior["unique_days"].clip(lower=1)
)


# ==============================
# Log-transform skewed features
# ==============================

for column in [
    "total_logons",
    "unique_pcs",
    "unique_days",
    "logons_per_day",
    "pcs_per_day"
]:
    behavior[column + "_log"] = np.log1p(
        behavior[column]
    )


# ==============================
# Select final behavioral features
# ==============================

final_features = behavior[
    [
        "user",
        "total_logons_log",
        "unique_pcs_log",
        "unique_days_log",
        "logons_per_day_log",
        "pcs_per_day_log",
        "after_hours_rate",
        "weekend_rate"
    ]
].copy()


# ==============================
# Save
# ==============================

final_features.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nBehavioral features created successfully!")
print("Shape:", final_features.shape)
print("Missing values:", final_features.isnull().sum().sum())
print("Saved to:", OUTPUT_FILE)

print("\nPreview:")
print(final_features.head(10).to_string(index=False))