import pandas as pd
import os

# ============================================================
# CERT r4.2 DAILY PER-USER FEATURE EXTRACTION
# ============================================================

DATA_PATH = r"D:\CERT_Dataset\r4.2\r4.2"
OUTPUT_PATH = r"data\daily_features.csv"

print("=" * 60)
print("CERT r4.2 DAILY FEATURE EXTRACTION")
print("=" * 60)


# ------------------------------------------------------------
# Helper function
# ------------------------------------------------------------

def prepare_date(df):
    """Convert date column to datetime and create daily date."""
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["day"] = df["date"].dt.date
    return df


# ============================================================
# 1. LOGON FEATURES
# ============================================================

print("\n[1/5] Processing logon.csv...")

logon_path = os.path.join(DATA_PATH, "logon.csv")

logon = pd.read_csv(
    logon_path,
    usecols=["date", "user", "pc", "activity"]
)

logon = prepare_date(logon)

logon["is_after_hours"] = (
    (logon["date"].dt.hour < 6) |
    (logon["date"].dt.hour >= 20)
).astype(int)

logon["is_weekend"] = (
    logon["date"].dt.dayofweek >= 5
).astype(int)

logon_daily = (
    logon.groupby(["user", "day"])
    .agg(
        total_logons=("activity", "count"),
        unique_pcs=("pc", "nunique"),
        after_hours_logons=("is_after_hours", "sum"),
        weekend_logons=("is_weekend", "sum")
    )
    .reset_index()
)

print("Logon daily rows:", len(logon_daily))


# ============================================================
# 2. FILE FEATURES
# ============================================================

print("\n[2/5] Processing file.csv...")

file_path = os.path.join(DATA_PATH, "file.csv")

file_daily_parts = []

for chunk in pd.read_csv(
    file_path,
    usecols=["date", "user", "pc", "filename"],
    chunksize=100000
):
    chunk = prepare_date(chunk)

    part = (
        chunk.groupby(["user", "day"])
        .agg(
            file_events=("filename", "count"),
            unique_files=("filename", "nunique")
        )
        .reset_index()
    )

    file_daily_parts.append(part)

file_daily = (
    pd.concat(file_daily_parts)
    .groupby(["user", "day"])
    .sum()
    .reset_index()
)

print("File daily rows:", len(file_daily))


# ============================================================
# 3. EMAIL FEATURES
# ============================================================

print("\n[3/5] Processing email.csv...")

email_path = os.path.join(DATA_PATH, "email.csv")

email_daily_parts = []

for chunk in pd.read_csv(
    email_path,
    usecols=["date", "user", "to"],
    chunksize=100000
):
    chunk = prepare_date(chunk)

    part = (
        chunk.groupby(["user", "day"])
        .agg(
            email_events=("to", "count"),
            unique_email_recipients=("to", "nunique")
        )
        .reset_index()
    )

    email_daily_parts.append(part)

email_daily = (
    pd.concat(email_daily_parts)
    .groupby(["user", "day"])
    .sum()
    .reset_index()
)

print("Email daily rows:", len(email_daily))


# ============================================================
# 4. HTTP FEATURES
# ============================================================

print("\n[4/5] Processing http.csv...")

http_path = os.path.join(DATA_PATH, "http.csv")

http_daily_parts = []

for chunk in pd.read_csv(
    http_path,
    usecols=["date", "user", "url"],
    chunksize=100000
):
    chunk = prepare_date(chunk)

    part = (
        chunk.groupby(["user", "day"])
        .agg(
            http_events=("url", "count"),
            unique_websites=("url", "nunique")
        )
        .reset_index()
    )

    http_daily_parts.append(part)

http_daily = (
    pd.concat(http_daily_parts)
    .groupby(["user", "day"])
    .sum()
    .reset_index()
)

print("HTTP daily rows:", len(http_daily))


# ============================================================
# 5. DEVICE / USB FEATURES
# ============================================================

print("\n[5/5] Processing device.csv...")

device_path = os.path.join(DATA_PATH, "device.csv")

device_daily_parts = []

for chunk in pd.read_csv(
    device_path,
    usecols=["date", "user", "pc", "activity"],
    chunksize=100000
):
    chunk = prepare_date(chunk)

    part = (
        chunk.groupby(["user", "day"])
        .agg(
            device_events=("activity", "count"),
            unique_device_pcs=("pc", "nunique")
        )
        .reset_index()
    )

    device_daily_parts.append(part)

device_daily = (
    pd.concat(device_daily_parts)
    .groupby(["user", "day"])
    .sum()
    .reset_index()
)

print("Device daily rows:", len(device_daily))


# ============================================================
# 6. COMBINE ALL DAILY FEATURES
# ============================================================

print("\nCombining all five activity sources...")

daily = logon_daily.copy()

daily = daily.merge(
    file_daily,
    on=["user", "day"],
    how="outer"
)

daily = daily.merge(
    email_daily,
    on=["user", "day"],
    how="outer"
)

daily = daily.merge(
    http_daily,
    on=["user", "day"],
    how="outer"
)

daily = daily.merge(
    device_daily,
    on=["user", "day"],
    how="outer"
)


# ------------------------------------------------------------
# Fill missing activity with zero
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

daily[feature_columns] = daily[feature_columns].fillna(0)


# ------------------------------------------------------------
# Sort data
# ------------------------------------------------------------

daily = daily.sort_values(
    ["user", "day"]
).reset_index(drop=True)


# ============================================================
# 7. SAVE
# ============================================================

os.makedirs("data", exist_ok=True)

daily.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\n" + "=" * 60)
print("DAILY FEATURE EXTRACTION COMPLETE")
print("=" * 60)

print("\nShape:", daily.shape)

print("\nColumns:")
for column in daily.columns:
    print(" -", column)

print("\nUsers:", daily["user"].nunique())

print("Days:", daily["day"].nunique())

print("\nMissing values:", daily.isnull().sum().sum())

print("\nSaved to:")
print(OUTPUT_PATH)

print("\nFirst 10 rows:")
print(daily.head(10))