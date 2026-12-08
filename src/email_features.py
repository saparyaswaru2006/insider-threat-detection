import pandas as pd
from config import EMAIL_FILE


def extract_email_features():
    print("Reading email data in chunks...")

    chunks = []

    for chunk in pd.read_csv(EMAIL_FILE, chunksize=100000):
        chunks.append(chunk)

    email = pd.concat(chunks, ignore_index=True)

    print(f"Total email records: {len(email):,}")

    print("\nColumns in email.csv:")
    print(email.columns.tolist())

    # Convert date column
    email["date"] = pd.to_datetime(
        email["date"],
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce"
    )

    # Time features
    email["hour"] = email["date"].dt.hour
    email["day_of_week"] = email["date"].dt.dayofweek

    email["after_hours"] = (
        (email["hour"] < 8) |
        (email["hour"] >= 18)
    )

    email["weekend"] = email["day_of_week"] >= 5

    # User-level features
    features = email.groupby("user").agg(
        total_emails=("id", "count"),
        unique_email_days=("date", lambda x: x.dt.date.nunique()),
        after_hours_emails=("after_hours", "sum"),
        weekend_emails=("weekend", "sum")
    ).reset_index()

    print("\nFeature extraction complete!")

    print(f"Number of users: {len(features)}")

    print("\nFeature columns:")
    print(features.columns.tolist())

    print("\nFirst 10 users:")
    print(features.head(10))

    # Save features
    output_path = "data/email_features.csv"
    features.to_csv(output_path, index=False)

    print(f"\nSaved features to: {output_path}")


if __name__ == "__main__":
    extract_email_features()