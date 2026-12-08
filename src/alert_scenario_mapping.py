import pandas as pd


# ============================================================
# Map Threat Scenario Indicators to ML Ensemble Alerts
# ============================================================

ENSEMBLE_FILE = "data/personalized_ensemble_results.csv"
SCENARIO_FILE = "data/threat_scenario_indicators.csv"
OUTPUT_FILE = "data/alert_scenario_mapping.csv"


print("Loading ensemble results...")
ensemble = pd.read_csv(ENSEMBLE_FILE)

print("Loading scenario indicators...")
scenarios = pd.read_csv(SCENARIO_FILE)

print(f"Ensemble shape: {ensemble.shape}")
print(f"Scenario shape: {scenarios.shape}")


# ------------------------------------------------------------
# Keep only the fields needed from the scenario file
# ------------------------------------------------------------

scenario_columns = [
    "user",
    "day",
    "data_theft_indicator",
    "ip_theft_indicator",
    "sabotage_indicator",
    "fraud_indicator",
    "accidental_leakage_indicator",
    "espionage_indicator",
    "scenario_indicator_count",
    "potential_scenarios",
]

scenarios = scenarios[scenario_columns]


# ------------------------------------------------------------
# Merge on user + day
# ------------------------------------------------------------

merged = ensemble.merge(
    scenarios,
    on=["user", "day"],
    how="left"
)


# ------------------------------------------------------------
# Fill missing scenario indicators
# ------------------------------------------------------------

indicator_columns = [
    "data_theft_indicator",
    "ip_theft_indicator",
    "sabotage_indicator",
    "fraud_indicator",
    "accidental_leakage_indicator",
    "espionage_indicator",
    "scenario_indicator_count",
]

for column in indicator_columns:
    merged[column] = merged[column].fillna(0).astype(int)

merged["potential_scenarios"] = (
    merged["potential_scenarios"]
    .fillna("No strong scenario indicator")
)


# ------------------------------------------------------------
# Identify high-risk ML alerts
# ------------------------------------------------------------

if "ensemble_alert" in merged.columns:
    alert_column = "ensemble_alert"

elif "is_alert" in merged.columns:
    alert_column = "is_alert"

else:
    raise ValueError(
        "Could not find the ensemble alert column. "
        "Available columns are:\n"
        + str(merged.columns.tolist())
    )


merged["ml_alert"] = merged[alert_column].astype(int)


# ------------------------------------------------------------
# Combined investigation priority
# ------------------------------------------------------------
#
# 0 = no ML alert
# 1 = ML alert only
# 2 = ML alert + one scenario indicator
# 3 = ML alert + multiple scenario indicators
#
# This is an investigation-priority field, NOT a probability.
# ------------------------------------------------------------

merged["investigation_priority"] = 0

merged.loc[
    merged["ml_alert"] == 1,
    "investigation_priority"
] = 1

merged.loc[
    (merged["ml_alert"] == 1)
    & (merged["scenario_indicator_count"] >= 1),
    "investigation_priority"
] = 2

merged.loc[
    (merged["ml_alert"] == 1)
    & (merged["scenario_indicator_count"] >= 2),
    "investigation_priority"
] = 3


# ------------------------------------------------------------
# Human-readable investigation label
# ------------------------------------------------------------

def priority_label(row):

    if row["investigation_priority"] == 3:
        return "High priority: anomaly + multiple scenario indicators"

    if row["investigation_priority"] == 2:
        return "Review: anomaly + scenario indicator"

    if row["investigation_priority"] == 1:
        return "Review: anomaly detected"

    return "No ML alert"


merged["investigation_label"] = merged.apply(
    priority_label,
    axis=1
)


# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

merged.to_csv(
    OUTPUT_FILE,
    index=False
)


# ------------------------------------------------------------
# Report
# ------------------------------------------------------------

print("\n========================================")
print("ALERT-SCENARIO MAPPING COMPLETE")
print("========================================")

print(f"Output file: {OUTPUT_FILE}")
print(f"Output shape: {merged.shape}")

print("\nML alert count:")
print(
    int(merged["ml_alert"].sum())
)

print("\nInvestigation priority counts:")
print(
    merged["investigation_priority"]
    .value_counts()
    .sort_index()
)


print("\nScenario indicators among ML alerts:")

alerts = merged[merged["ml_alert"] == 1]

for column in [
    "data_theft_indicator",
    "ip_theft_indicator",
    "sabotage_indicator",
    "fraud_indicator",
    "accidental_leakage_indicator",
    "espionage_indicator",
]:

    count = int(alerts[column].sum())

    print(
        f"{column}: {count:,}"
    )


print("\nHigh-priority examples:")

high_priority = merged[
    merged["investigation_priority"] == 3
]

print(
    high_priority[
        [
            "user",
            "day",
            "ensemble_score",
            "potential_scenarios",
            "investigation_label",
        ]
    ]
    .head(10)
    .to_string(index=False)
)


print("\nDone.")