import pandas as pd
from config import LOGON_FILE


def create_logon_features():

    print("Reading logon data in chunks...")

    # Store aggregated information for each user
    user_features = {}

    # Read the huge CSV in manageable chunks
    for chunk in pd.read_csv(
        LOGON_FILE,
        chunksize=100_000
    ):

        # Convert date column to datetime
        chunk["date"] = pd.to_datetime(
            chunk["date"],
            format="%d/%m/%Y %H:%M:%S",
            errors="coerce"
        )

        # Remove invalid dates
        chunk = chunk.dropna(subset=["date"])

        # Extract useful time information
        chunk["hour"] = chunk["date"].dt.hour
        chunk["day_of_week"] = chunk["date"].dt.dayofweek

        # Define unusual working hours
        chunk["after_hours"] = (
            (chunk["hour"] < 8) |
            (chunk["hour"] >= 18)
        )

        # Define weekends
        chunk["weekend"] = chunk["day_of_week"] >= 5

        # Aggregate per user
        for user, group in chunk.groupby("user"):

            if user not in user_features:
                user_features[user] = {
                    "total_logons": 0,
                    "pcs": set(),
                    "after_hours_logons": 0,
                    "weekend_logons": 0,
                    "dates": set()
                }

            user_features[user]["total_logons"] += len(group)

            user_features[user]["pcs"].update(
                group["pc"].dropna().unique()
            )

            user_features[user]["after_hours_logons"] += (
                group["after_hours"].sum()
            )

            user_features[user]["weekend_logons"] += (
                group["weekend"].sum()
            )

            user_features[user]["dates"].update(
                group["date"].dt.date.unique()
            )

    # Convert aggregated information into a DataFrame
    rows = []

    for user, data in user_features.items():

        rows.append({
            "user": user,
            "total_logons": data["total_logons"],
            "unique_pcs": len(data["pcs"]),
            "after_hours_logons": data["after_hours_logons"],
            "weekend_logons": data["weekend_logons"],
            "unique_days": len(data["dates"])
        })

    features = pd.DataFrame(rows)

    return features


if __name__ == "__main__":

    features = create_logon_features()

    print("\nFeature extraction complete!")
    print("\nNumber of users:", len(features))

    print("\nFeature columns:")
    print(features.columns.tolist())

    print("\nFirst 10 users:")
    print(features.head(10))

    # Save the generated features
    output_file = "data/logon_features.csv"
    features.to_csv(output_file, index=False)

    print(f"\nSaved features to: {output_file}")