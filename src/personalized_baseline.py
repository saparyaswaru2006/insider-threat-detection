import pandas as pd
import numpy as np

INPUT_FILE = "data/daily_features.csv"
OUTPUT_FILE = "data/personalized_baseline_features.csv"

print("=" * 60)
print("PERSONALIZED USER-HISTORY BASELINE")
print("=" * 60)

# ---------------------------------------------------------
# 1. Load daily features
# ---------------------------------------------------------
print("\nLoading daily features...")

df = pd.read_csv(INPUT_FILE)

df["day"] = pd.to_datetime(df["day"])
df = df.sort_values(["user", "day"]).reset_index(drop=True)

print("Input shape:", df.shape)
print("Users:", df["user"].nunique())
print("Date range:", df["day"].min().date(), "to", df["day"].max().date())

# ---------------------------------------------------------
# 2. Behavioral features
# ---------------------------------------------------------
behavior_features = [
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
# 3. Calculate rolling personal baseline
# ---------------------------------------------------------
print("\nCalculating personal historical baselines...")

for feature in behavior_features:

    # Previous 30 days of the SAME user.
    # shift(1) prevents today's activity from influencing
    # today's own baseline.
    rolling_mean = (
        df.groupby("user")[feature]
        .transform(
            lambda x: x.shift(1).rolling(
                window=30,
                min_periods=3
            ).mean()
        )
    )

    rolling_std = (
        df.groupby("user")[feature]
        .transform(
            lambda x: x.shift(1).rolling(
                window=30,
                min_periods=3
            ).std()
        )
    )

    # For users with insufficient history, use the user's
    # overall historical mean/std available before that day.
    expanding_mean = (
        df.groupby("user")[feature]
        .transform(
            lambda x: x.shift(1).expanding(
                min_periods=1
            ).mean()
        )
    )

    expanding_std = (
        df.groupby("user")[feature]
        .transform(
            lambda x: x.shift(1).expanding(
                min_periods=2
            ).std()
        )
    )

    baseline_mean = rolling_mean.fillna(expanding_mean)
    baseline_std = rolling_std.fillna(expanding_std)

    # If standard deviation is zero or unavailable,
    # use a small value to avoid division by zero.
    baseline_std = baseline_std.replace(
        [np.inf, -np.inf],
        np.nan
    )

    baseline_std = baseline_std.fillna(1.0)
    baseline_std = baseline_std.mask(
        baseline_std < 1e-6,
        1.0
    )

    # Store personal baseline
    df[f"{feature}_personal_mean"] = baseline_mean
    df[f"{feature}_personal_std"] = baseline_std

    # Personal deviation / z-score
    df[f"{feature}_personal_z"] = (
        (df[feature] - baseline_mean) / baseline_std
    )

# ---------------------------------------------------------
# 4. Clean numerical values
# ---------------------------------------------------------
print("\nCleaning numerical values...")

numeric_columns = df.select_dtypes(
    include=[np.number]
).columns

df[numeric_columns] = df[numeric_columns].replace(
    [np.inf, -np.inf],
    np.nan
)

df[numeric_columns] = df[numeric_columns].fillna(0)

# ---------------------------------------------------------
# 5. Save
# ---------------------------------------------------------
df.to_csv(
    OUTPUT_FILE,
    index=False
)

# ---------------------------------------------------------
# 6. Verification
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("PERSONALIZED BASELINE COMPLETE")
print("=" * 60)

print("\nOutput shape:", df.shape)
print("Users:", df["user"].nunique())
print("Missing values:", df.isna().sum().sum())
print(
    "Infinite values:",
    np.isinf(
        df.select_dtypes(include=[np.number]).to_numpy()
    ).sum()
)

personal_z_columns = [
    col for col in df.columns
    if col.endswith("_personal_z")
]

print(
    "\nPersonalized z-score features:",
    len(personal_z_columns)
)

print("\nExample personalized features:")
print(personal_z_columns[:12])

print("\nResults saved to:")
print(OUTPUT_FILE)