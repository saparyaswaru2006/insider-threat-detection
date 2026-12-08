import pandas as pd

# Paths
LOGON_FILE = r"D:\CERT_Dataset\r4.2\r4.2\logon.csv"
LABEL_FILE = r"D:\CERT_Dataset\insiders.csv"

# Load insider labels
labels = pd.read_csv(LABEL_FILE)

# Keep only r4.2
labels = labels[labels["dataset"].astype(str) == "4.2"].copy()

# Convert dates
labels["start"] = pd.to_datetime(labels["start"], errors="coerce")
labels["end"] = pd.to_datetime(labels["end"], errors="coerce")

print("r4.2 insider cases:", len(labels))
print("Unique insider users:", labels["user"].nunique())

# Load logon data
logon = pd.read_csv(LOGON_FILE)

# Convert logon date
logon["date"] = pd.to_datetime(logon["date"], errors="coerce")

print("Logon records loaded:", len(logon))

# Create behavioral features
results = []

for _, row in labels.iterrows():

    user = row["user"]
    start = row["start"]
    end = row["end"]

    user_logs = logon[logon["user"] == user]

    # Activity during insider period
    threat_logs = user_logs[
        (user_logs["date"] >= start) &
        (user_logs["date"] <= end)
    ]

    # Activity before insider period
    baseline_logs = user_logs[
        user_logs["date"] < start
    ]

    results.append({
        "user": user,
        "scenario": row["scenario"],
        "threat_logons": len(threat_logs),
        "baseline_logons": len(baseline_logs),
        "threat_unique_pcs": threat_logs["pc"].nunique(),
        "baseline_unique_pcs": baseline_logs["pc"].nunique(),
        "threat_after_hours": (
            (threat_logs["date"].dt.hour < 7) |
            (threat_logs["date"].dt.hour >= 19)
        ).sum(),
        "baseline_after_hours": (
            (baseline_logs["date"].dt.hour < 7) |
            (baseline_logs["date"].dt.hour >= 19)
        ).sum()
    })

behavioral_df = pd.DataFrame(results)

# Save
output_file = "data/logon_behavioral_features.csv"
behavioral_df.to_csv(output_file, index=False)

print("\nBehavioral features created successfully!")
print("Shape:", behavioral_df.shape)
print("Saved to:", output_file)

print(behavioral_df.head(10))