import pandas as pd


def combine_features():

    print("Loading feature files...")

    # Load all feature files
    logon = pd.read_csv("data/logon_features.csv")
    file = pd.read_csv("data/file_features.csv")
    email = pd.read_csv("data/email_features.csv")
    http = pd.read_csv("data/http_features.csv")
    device = pd.read_csv("data/device_features.csv")
    psychometric = pd.read_csv("data/psychometric_features.csv")

    print("\nRows in each feature file:")
    print("Logon:", len(logon))
    print("File:", len(file))
    print("Email:", len(email))
    print("HTTP:", len(http))
    print("Device:", len(device))
    print("Psychometric:", len(psychometric))

    # Start with psychometric data
    master = psychometric.copy()

    # Merge logon features
    master = master.merge(
        logon,
        on="user",
        how="left"
    )

    # Merge file features
    master = master.merge(
        file,
        on="user",
        how="left"
    )

    # Merge email features
    master = master.merge(
        email,
        on="user",
        how="left"
    )

    # Merge HTTP features
    master = master.merge(
        http,
        on="user",
        how="left"
    )

    # Merge device features
    master = master.merge(
        device,
        on="user",
        how="left"
    )

    print("\nMaster dataset created!")

    print("Number of users:", len(master))
    print("Number of features:", len(master.columns))

    print("\nColumns:")
    print(master.columns.tolist())

    # Identify numeric columns
    numeric_columns = master.select_dtypes(
        include="number"
    ).columns

    # Activity features that are missing mean zero activity
    master[numeric_columns] = master[numeric_columns].fillna(0)

    print("\nMissing values after filling:")
    print(master.isnull().sum().sum())

    print("\nFirst 10 users:")
    print(master.head(10))

    # Save master dataset
    output_path = "data/master_features.csv"

    master.to_csv(
        output_path,
        index=False
    )

    print("\nSaved master dataset to:")
    print(output_path)


if __name__ == "__main__":
    combine_features()