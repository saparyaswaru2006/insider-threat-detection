import pandas as pd
from config import DEVICE_FILE


def extract_device_features():
    print("Reading device data in chunks...")

    chunks = []

    for chunk in pd.read_csv(DEVICE_FILE, chunksize=100000):
        chunks.append(chunk)

    device = pd.concat(chunks, ignore_index=True)

    print(f"Total device records: {len(device):,}")

    print("\nColumns in device.csv:")
    print(device.columns.tolist())

    # Convert date column
    device["date"] = pd.to_datetime(
        device["date"],
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce"
    )

    # Time features
    device["hour"] = device["date"].dt.hour
    device["day_of_week"] = device["date"].dt.dayofweek

    device["after_hours"] = (
        (device["hour"] < 8) |
        (device["hour"] >= 18)
    )

    device["weekend"] = device["day_of_week"] >= 5

    # User-level features
    features = device.groupby("user").agg(
        total_device_events=("id", "count"),
        unique_device_actions=("activity", "nunique"),
        after_hours_device_events=("after_hours", "sum"),
        weekend_device_events=("weekend", "sum"),
        unique_device_days=("date", lambda x: x.dt.date.nunique())
    ).reset_index()

    print("\nFeature extraction complete!")

    print(f"Number of users: {len(features)}")

    print("\nFeature columns:")
    print(features.columns.tolist())

    print("\nFirst 10 users:")
    print(features.head(10))

    # Save features
    output_path = "data/device_features.csv"
    features.to_csv(output_path, index=False)

    print(f"\nSaved features to: {output_path}")


if __name__ == "__main__":
    extract_device_features()