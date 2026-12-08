import pandas as pd


def inspect_master():

    print("Loading master dataset...")

    df = pd.read_csv("data/master_features.csv")

    print("\n" + "=" * 60)
    print("BASIC INFORMATION")
    print("=" * 60)

    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\n" + "=" * 60)
    print("DATA TYPES")
    print("=" * 60)

    print(df.dtypes)

    print("\n" + "=" * 60)
    print("MISSING VALUES")
    print("=" * 60)

    missing = df.isnull().sum()

    print(missing[missing > 0])

    if missing.sum() == 0:
        print("No missing values!")

    print("\n" + "=" * 60)
    print("DUPLICATE USERS")
    print("=" * 60)

    duplicate_users = df["user"].duplicated().sum()

    print("Duplicate user rows:", duplicate_users)

    print("\n" + "=" * 60)
    print("SUMMARY STATISTICS")
    print("=" * 60)

    print(df.describe().T)

    print("\n" + "=" * 60)
    print("FIRST 10 USERS")
    print("=" * 60)

    print(df.head(10))


if __name__ == "__main__":
    inspect_master()