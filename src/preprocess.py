import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


def preprocess_data():

    print("Loading master dataset...")

    df = pd.read_csv("data/master_features.csv")

    print("Original shape:", df.shape)

    # Keep user IDs separately
    users = df["user"].copy()

    # Remove user ID before machine learning
    X = df.drop(columns=["user"])

    print("\nNumber of features:", X.shape[1])

    # Check for infinite values
    print("\nChecking for infinite values...")

    infinite_count = np.isinf(X.select_dtypes(include="number")).sum().sum()

    print("Infinite values:", infinite_count)

    # Replace infinite values with NaN
    X = X.replace([np.inf, -np.inf], np.nan)

    # Fill any resulting missing values with median
    X = X.fillna(X.median(numeric_only=True))

    # Standardize all numerical features
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    # Convert back to DataFrame
    X_scaled = pd.DataFrame(
        X_scaled,
        columns=X.columns
    )

    # Add user IDs back
    X_scaled.insert(0, "user", users)

    print("\nPreprocessing complete!")

    print("Processed shape:", X_scaled.shape)

    print("\nFirst 10 rows:")
    print(X_scaled.head(10))

    print("\nChecking means:")
    print(X_scaled.iloc[:, 1:].mean().round(3))

    print("\nChecking standard deviations:")
    print(X_scaled.iloc[:, 1:].std().round(3))

    # Save processed dataset
    output_path = "data/processed_features.csv"

    X_scaled.to_csv(
        output_path,
        index=False
    )

    print("\nSaved processed dataset to:")
    print(output_path)


if __name__ == "__main__":
    preprocess_data()