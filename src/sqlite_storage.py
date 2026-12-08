import pandas as pd
import sqlite3
import os

# ============================================================
# SQLITE FEATURE STORAGE
# CERT r4.2
# ============================================================

INPUT_PATH = r"data\peer_normalized_features.csv"
DATABASE_PATH = r"data\insider_threat_features.db"
TABLE_NAME = "daily_features"

print("=" * 60)
print("SQLITE FEATURE STORAGE")
print("=" * 60)

# ------------------------------------------------------------
# 1. Load normalized feature dataset
# ------------------------------------------------------------

print("\nLoading peer-normalized features...")

df = pd.read_csv(INPUT_PATH)

print("Input shape:", df.shape)

# ------------------------------------------------------------
# 2. Connect to SQLite database
# ------------------------------------------------------------

print("\nCreating SQLite database...")

os.makedirs("data", exist_ok=True)

connection = sqlite3.connect(DATABASE_PATH)

# ------------------------------------------------------------
# 3. Store feature matrix
# ------------------------------------------------------------

print("Writing feature matrix to SQLite...")

df.to_sql(
    TABLE_NAME,
    connection,
    if_exists="replace",
    index=False
)

# ------------------------------------------------------------
# 4. Verify database contents
# ------------------------------------------------------------

cursor = connection.cursor()

cursor.execute(
    f"SELECT COUNT(*) FROM {TABLE_NAME}"
)

row_count = cursor.fetchone()[0]

cursor.execute(
    f"PRAGMA table_info({TABLE_NAME})"
)

columns = cursor.fetchall()

# ------------------------------------------------------------
# 5. Close database
# ------------------------------------------------------------

connection.close()

# ------------------------------------------------------------
# 6. Display results
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("SQLITE STORAGE COMPLETE")
print("=" * 60)

print("\nDatabase:")
print(DATABASE_PATH)

print("\nTable:")
print(TABLE_NAME)

print("\nRows stored:", row_count)

print("Columns stored:", len(columns))

print("\nColumn names:")

for column in columns:
    print(" -", column[1])

print("\nDatabase successfully created and verified.")