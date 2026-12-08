import pandas as pd
import numpy as np


# ============================================================
# Threat Scenario Indicators
# ============================================================
# These are transparent heuristic indicators.
# They are NOT ground-truth six-class threat predictions.
#
# Scenarios:
# 1. Data Theft
# 2. IP Theft
# 3. Sabotage
# 4. Fraud
# 5. Accidental Leakage
# 6. Espionage
# ============================================================


INPUT_FILE = "data/personalized_baseline_features.csv"
OUTPUT_FILE = "data/threat_scenario_indicators.csv"


print("Loading personalized baseline features...")
df = pd.read_csv(INPUT_FILE)

print(f"Input shape: {df.shape}")


# ------------------------------------------------------------
# Helper function
# ------------------------------------------------------------

def z(df, column):
    """Return a z-score column if available."""
    if column in df.columns:
        return df[column].fillna(0)
    return pd.Series(0, index=df.index)


# ------------------------------------------------------------
# Extract personalized deviations
# ------------------------------------------------------------

file_events = z(df, "file_events_personal_z")
unique_files = z(df, "unique_files_personal_z")

email_events = z(df, "email_events_personal_z")
email_recipients = z(df, "unique_email_recipients_personal_z")

http_events = z(df, "http_events_personal_z")
websites = z(df, "unique_websites_personal_z")

device_events = z(df, "device_events_personal_z")
device_pcs = z(df, "unique_device_pcs_personal_z")

logons = z(df, "total_logons_personal_z")
after_hours = z(df, "after_hours_logons_personal_z")

unique_pcs = z(df, "unique_pcs_personal_z")


# ------------------------------------------------------------
# Thresholds
# ------------------------------------------------------------

HIGH = 2.0
MODERATE = 1.0


# ------------------------------------------------------------
# 1. DATA THEFT
# ------------------------------------------------------------
# Strong file activity combined with device activity.
#
# Rationale:
# Large/unusual file access together with unusual device
# activity can indicate possible data movement.
#
# This does NOT prove data theft.
# ------------------------------------------------------------

data_theft = (
    ((file_events >= HIGH) | (unique_files >= HIGH))
    & ((device_events >= MODERATE) | (device_pcs >= MODERATE))
)


# ------------------------------------------------------------
# 2. IP THEFT
# ------------------------------------------------------------
# Unusual file access combined with unusual web/device activity.
#
# This is an indicator only because the dataset cannot directly
# determine whether intellectual property was stolen.
# ------------------------------------------------------------

ip_theft = (
    ((file_events >= HIGH) | (unique_files >= HIGH))
    & (
        (http_events >= MODERATE)
        | (websites >= MODERATE)
        | (device_events >= MODERATE)
    )
)


# ------------------------------------------------------------
# 3. SABOTAGE
# ------------------------------------------------------------
# r4.2 does not provide a reliable explicit "delete" or
# "destroy" event field in the file activity we inspected.
#
# Therefore this indicator is intentionally conservative.
#
# It identifies unusually high file/device activity that could
# warrant investigation, rather than claiming sabotage.
# ------------------------------------------------------------

sabotage = (
    (file_events >= HIGH)
    & (
        (device_events >= HIGH)
        | (unique_files >= HIGH)
    )
)


# ------------------------------------------------------------
# 4. FRAUD
# ------------------------------------------------------------
# The available logs do not directly contain financial or
# transaction records.
#
# Therefore this is only a behavioural anomaly indicator based
# on unusual login/email/web activity.
# ------------------------------------------------------------

fraud = (
    (
        (logons >= MODERATE)
        | (email_events >= MODERATE)
        | (http_events >= MODERATE)
    )
    & (
        (email_recipients >= MODERATE)
        | (websites >= MODERATE)
    )
)


# ------------------------------------------------------------
# 5. ACCIDENTAL LEAKAGE
# ------------------------------------------------------------
# Unusual email activity and recipient activity together with
# unusual file activity.
#
# We do NOT infer intent from the email content.
# ------------------------------------------------------------

accidental_leakage = (
    (email_events >= MODERATE)
    & (email_recipients >= MODERATE)
    & (
        (file_events >= MODERATE)
        | (unique_files >= MODERATE)
    )
)


# ------------------------------------------------------------
# 6. ESPIONAGE
# ------------------------------------------------------------
# Combination of unusual after-hours activity and unusual
# access/communication behaviour.
#
# This is only an investigation indicator.
# ------------------------------------------------------------

espionage = (
    (after_hours >= HIGH)
    & (
        (file_events >= MODERATE)
        | (unique_files >= MODERATE)
        | (http_events >= MODERATE)
        | (email_events >= MODERATE)
        | (device_events >= MODERATE)
    )
)


# ------------------------------------------------------------
# Store indicators
# ------------------------------------------------------------

df["data_theft_indicator"] = data_theft.astype(int)
df["ip_theft_indicator"] = ip_theft.astype(int)
df["sabotage_indicator"] = sabotage.astype(int)
df["fraud_indicator"] = fraud.astype(int)
df["accidental_leakage_indicator"] = accidental_leakage.astype(int)
df["espionage_indicator"] = espionage.astype(int)


# ------------------------------------------------------------
# Scenario count
# ------------------------------------------------------------

indicator_columns = [
    "data_theft_indicator",
    "ip_theft_indicator",
    "sabotage_indicator",
    "fraud_indicator",
    "accidental_leakage_indicator",
    "espionage_indicator",
]

df["scenario_indicator_count"] = df[indicator_columns].sum(axis=1)


# ------------------------------------------------------------
# Human-readable scenario summary
# ------------------------------------------------------------

def scenario_summary(row):
    scenarios = []

    if row["data_theft_indicator"] == 1:
        scenarios.append("Data theft")

    if row["ip_theft_indicator"] == 1:
        scenarios.append("IP theft")

    if row["sabotage_indicator"] == 1:
        scenarios.append("Sabotage")

    if row["fraud_indicator"] == 1:
        scenarios.append("Fraud")

    if row["accidental_leakage_indicator"] == 1:
        scenarios.append("Accidental leakage")

    if row["espionage_indicator"] == 1:
        scenarios.append("Espionage")

    if not scenarios:
        return "No strong scenario indicator"

    return "; ".join(scenarios)


df["potential_scenarios"] = df.apply(
    scenario_summary,
    axis=1
)


# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

df.to_csv(OUTPUT_FILE, index=False)


# ------------------------------------------------------------
# Report
# ------------------------------------------------------------

print("\n========================================")
print("THREAT SCENARIO INDICATORS COMPLETE")
print("========================================")

print(f"Output file: {OUTPUT_FILE}")
print(f"Output shape: {df.shape}")

print("\nIndicator counts:")

for column in indicator_columns:
    count = int(df[column].sum())
    percentage = count / len(df) * 100

    print(
        f"{column}: "
        f"{count:,} rows "
        f"({percentage:.2f}%)"
    )

print("\nRows with at least one scenario indicator:")
print(
    int((df["scenario_indicator_count"] > 0).sum())
)

print("\nScenario summary examples:")
print(
    df[
        [
            "user",
            "day",
            "scenario_indicator_count",
            "potential_scenarios",
        ]
    ]
    .loc[df["scenario_indicator_count"] > 0]
    .head(10)
    .to_string(index=False)
)

print("\nDone.")