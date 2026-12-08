import pandas as pd
from config import LOGON_FILE

print("Reading a small sample of logon.csv...")

df = pd.read_csv(
    LOGON_FILE,
    nrows=10
)

print("\nFirst 10 rows:")
print(df)

print("\nColumns:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nShape of sample:")
print(df.shape)