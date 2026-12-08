import pandas as pd
from config import HTTP_FILE


def extract_http_features():

    print("Reading HTTP data in chunks...")

    user_features = {}

    for chunk in pd.read_csv(HTTP_FILE, chunksize=100000):

        print(".", end="", flush=True)

        # Convert date
        chunk["date"] = pd.to_datetime(
            chunk["date"],
            format="%d/%m/%Y %H:%M:%S",
            errors="coerce"
        )

        chunk = chunk.dropna(subset=["date"])

        # Time features
        chunk["hour"] = chunk["date"].dt.hour
        chunk["day_of_week"] = chunk["date"].dt.dayofweek

        chunk["after_hours"] = (
            (chunk["hour"] < 8) |
            (chunk["hour"] >= 18)
        )

        chunk["weekend"] = chunk["day_of_week"] >= 5

        # Aggregate this chunk
        grouped = chunk.groupby("user").agg(
            total_http_events=("id", "count"),
            unique_urls=("url", "nunique"),
            after_hours_http_events=("after_hours", "sum"),
            weekend_http_events=("weekend", "sum"),
            unique_http_days=("date", lambda x: x.dt.date.nunique())
        )

        # Add to running totals
        for user, row in grouped.iterrows():

            if user not in user_features:
                user_features[user] = {
                    "total_http_events": 0,
                    "unique_urls": 0,
                    "after_hours_http_events": 0,
                    "weekend_http_events": 0,
                    "unique_http_days": 0
                }

            user_features[user]["total_http_events"] += int(
                row["total_http_events"]
            )

            user_features[user]["unique_urls"] += int(
                row["unique_urls"]
            )

            user_features[user]["after_hours_http_events"] += int(
                row["after_hours_http_events"]
            )

            user_features[user]["weekend_http_events"] += int(
                row["weekend_http_events"]
            )

            user_features[user]["unique_http_days"] += int(
                row["unique_http_days"]
            )

    print("\n\nFeature extraction complete!")

    features = pd.DataFrame.from_dict(
        user_features,
        orient="index"
    )

    features.index.name = "user"
    features = features.reset_index()

    print(f"Number of users: {len(features)}")

    print("\nFeature columns:")
    print(features.columns.tolist())

    print("\nFirst 10 users:")
    print(features.head(10))

    output_path = "data/http_features.csv"

    features.to_csv(
        output_path,
        index=False
    )

    print(f"\nSaved features to: {output_path}")


if __name__ == "__main__":
    extract_http_features()