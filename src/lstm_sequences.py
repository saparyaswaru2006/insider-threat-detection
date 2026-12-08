import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

INPUT_FILE = "data/peer_normalized_features.csv"
OUTPUT_FILE = "data/lstm_sequences.npz"

SEQUENCE_LENGTH = 30

print("=" * 60)
print("LSTM AUTOENCODER — SEQUENCE PREPARATION")
print("=" * 60)

print("\nLoading peer-normalized daily features...")

df = pd.read_csv(INPUT_FILE)

df["day"] = pd.to_datetime(df["day"])

print("Input shape:", df.shape)

# ------------------------------------------------------------
# Identify feature columns
# ------------------------------------------------------------

identifier_columns = ["user", "day"]

feature_columns = [
    col for col in df.columns
    if col not in identifier_columns
]

print("\nNumber of features:", len(feature_columns))

# ------------------------------------------------------------
# Sort chronologically
# ------------------------------------------------------------

df = df.sort_values(["user", "day"]).reset_index(drop=True)

# ------------------------------------------------------------
# Create complete user-day calendar
# ------------------------------------------------------------

print("\nCreating complete user-day calendar...")

all_users = df["user"].unique()

min_day = df["day"].min()
max_day = df["day"].max()

all_days = pd.date_range(min_day, max_day, freq="D")

complete_index = pd.MultiIndex.from_product(
    [all_users, all_days],
    names=["user", "day"]
)

complete_df = complete_index.to_frame(index=False)

print("Complete calendar shape:", complete_df.shape)

# ------------------------------------------------------------
# Merge activity data onto complete calendar
# ------------------------------------------------------------

print("\nFilling missing user-days with zero activity...")

df = complete_df.merge(
    df,
    on=["user", "day"],
    how="left"
)

df[feature_columns] = df[feature_columns].fillna(0)

print("Completed shape:", df.shape)

print(
    "Missing values after filling:",
    df[feature_columns].isna().sum().sum()
)

# ------------------------------------------------------------
# Scale features
# ------------------------------------------------------------

print("\nStandardizing features...")

scaler = StandardScaler()

df[feature_columns] = scaler.fit_transform(
    df[feature_columns]
)

# ------------------------------------------------------------
# Build sequences
# ------------------------------------------------------------

print("\nBuilding 30-day sequences...")

sequences = []
sequence_users = []
sequence_end_dates = []

for user, user_df in df.groupby("user"):

    user_df = user_df.sort_values("day")

    values = user_df[feature_columns].values
    dates = user_df["day"].values

    if len(values) < SEQUENCE_LENGTH:
        continue

    for i in range(len(values) - SEQUENCE_LENGTH + 1):

        sequence = values[
            i:i + SEQUENCE_LENGTH
        ]

        sequences.append(sequence)

        sequence_users.append(user)

        sequence_end_dates.append(
            dates[i + SEQUENCE_LENGTH - 1]
        )

X = np.array(sequences)

users = np.array(sequence_users)

end_dates = np.array(sequence_end_dates)

print("\n" + "=" * 60)
print("SEQUENCE PREPARATION COMPLETE")
print("=" * 60)

print("Sequence shape:", X.shape)
print("Number of sequences:", len(X))
print("Sequence length:", SEQUENCE_LENGTH)
print("Number of features:", len(feature_columns))
print("Number of users:", len(np.unique(users)))

# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

np.savez_compressed(
    OUTPUT_FILE,
    X=X,
    users=users,
    end_dates=end_dates,
    feature_columns=np.array(feature_columns)
)

print("\nSaved to:")
print(OUTPUT_FILE)