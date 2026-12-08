import pandas as pd
from config import PSYCHOMETRIC_FILE


def extract_psychometric_features():

    print("Reading psychometric data...")

    psychometric = pd.read_csv(PSYCHOMETRIC_FILE)

    print(f"Number of records: {len(psychometric)}")

    print("\nColumns:")
    print(psychometric.columns.tolist())

    # Keep only the columns needed for modelling
    features = psychometric[
        ["user_id", "O", "C", "E", "A", "N"]
    ].copy()

    # Rename user_id so it matches the other datasets
    features = features.rename(
        columns={
            "user_id": "user"
        }
    )

    print("\nFeature extraction complete!")

    print(f"Number of users: {len(features)}")

    print("\nFeature columns:")
    print(features.columns.tolist())

    print("\nFirst 10 users:")
    print(features.head(10))

    # Save features
    output_path = "data/psychometric_features.csv"

    features.to_csv(
        output_path,
        index=False
    )

    print(f"\nSaved features to: {output_path}")


if __name__ == "__main__":
    extract_psychometric_features()