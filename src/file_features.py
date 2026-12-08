import pandas as pd
from config import FILE_FILE


def extract_file_features():
    print("Reading file data in chunks...")

    chunks = []

    for chunk in pd.read_csv(FILE_FILE, chunksize=100000):
        chunks.append(chunk)

    file = pd.concat(chunks, ignore_index=True)

    print(f"Total file records: {len(file):,}")

    # Show the actual columns in CERT r4.2
    print("\nColumns in file.csv:")
    print(file.columns.tolist())

    # Convert date column
    file["date"] = pd.to_datetime(
        file["date"],
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce"
    )

    # Create time-based features
    file["hour"] = file["date"].dt.hour
    file["day_of_week"] = file["date"].dt.dayofweek

    file["after_hours"] = (
        (file["hour"] < 8) |
        (file["hour"] >= 18)
    )

    file["weekend"] = file["day_of_week"] >= 5

    # User-level features
    features = file.groupby("user").agg(
        total_file_events=("id", "count"),
        unique_files=("filename", "nunique"),
        after_hours_file_events=("after_hours", "sum"),
        weekend_file_events=("weekend", "sum"),
        unique_file_days=("date", lambda x: x.dt.date.nunique())
    ).reset_index()

    print("\nFeature extraction complete!")

    print(f"Number of users: {len(features)}")

    print("\nFeature columns:")
    print(features.columns.tolist())

    print("\nFirst 10 users:")
    print(features.head(10))

    # Save features
    output_path = "data/file_features.csv"
    features.to_csv(output_path, index=False)

    print(f"\nSaved features to: {output_path}")


if __name__ == "__main__":
    extract_file_features()