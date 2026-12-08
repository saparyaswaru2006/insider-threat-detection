import pandas as pd
import numpy as np

ENSEMBLE_FILE = "data/personalized_ensemble_results.csv"
FEATURE_FILE = "data/personalized_baseline_features.csv"
OUTPUT_FILE = "data/alert_explanations.csv"

print("=" * 60)
print("PLAIN-ENGLISH ALERT EXPLANATIONS")
print("=" * 60)

# ---------------------------------------------------------
# 1. Load ensemble alerts
# ---------------------------------------------------------
print("\nLoading ensemble results...")

alerts = pd.read_csv(ENSEMBLE_FILE)

alerts["day"] = pd.to_datetime(alerts["day"])
alerts["user"] = alerts["user"].astype(str)

alerts = alerts[
    alerts["ensemble_alert"] == 1
].copy()

print("Alerts loaded:", len(alerts))


# ---------------------------------------------------------
# 2. Load personalized behavioral features
# ---------------------------------------------------------
print("\nLoading personalized behavioral features...")

features = pd.read_csv(FEATURE_FILE)

features["day"] = pd.to_datetime(features["day"])
features["user"] = features["user"].astype(str)

print("Feature rows:", len(features))


# ---------------------------------------------------------
# 3. Keep only features needed for explanations
# ---------------------------------------------------------
behavior_features = [
    "total_logons",
    "unique_pcs",
    "after_hours_logons",
    "weekend_logons",
    "file_events",
    "unique_files",
    "email_events",
    "unique_email_recipients",
    "http_events",
    "unique_websites",
    "device_events",
    "unique_device_pcs"
]

personal_z_features = [
    feature + "_personal_z"
    for feature in behavior_features
]


# ---------------------------------------------------------
# 4. Merge alerts with behavioral features
# ---------------------------------------------------------
print("\nMerging alerts with behavioral data...")

merged = pd.merge(
    alerts[
        [
            "user",
            "day",
            "ensemble_score",
            "personalized_if_normalized",
            "lstm_anomaly_score"
        ]
    ],
    features[
        ["user", "day"]
        + behavior_features
        + personal_z_features
    ],
    on=["user", "day"],
    how="left"
)

print("Merged alert rows:", len(merged))


# ---------------------------------------------------------
# 5. Explanation generator
# ---------------------------------------------------------

feature_names = {
    "total_logons": "login activity",
    "unique_pcs": "computer usage",
    "after_hours_logons": "after-hours login activity",
    "weekend_logons": "weekend login activity",
    "file_events": "file activity",
    "unique_files": "number of different files accessed",
    "email_events": "email activity",
    "unique_email_recipients": "email recipient activity",
    "http_events": "web activity",
    "unique_websites": "number of different websites visited",
    "device_events": "device activity",
    "unique_device_pcs": "number of computers used for device activity"
}


def generate_explanation(row):

    deviations = []

    for feature in behavior_features:

        z_column = feature + "_personal_z"

        value = row[z_column]

        if pd.isna(value):
            continue

        # Absolute deviation from personal baseline
        deviations.append(
            (
                feature,
                float(value),
                abs(float(value))
            )
        )

    if not deviations:
        return (
            f"{row['user']} showed an unusual behavioral pattern "
            f"on {row['day'].date()}."
        )

    # Sort by strongest personal deviation
    deviations.sort(
        key=lambda x: x[2],
        reverse=True
    )

    # Keep the strongest three contributing behavioral changes
    top = deviations[:3]

    descriptions = []

    for feature, z_value, _ in top:

        name = feature_names[feature]

        if z_value >= 2:
            descriptions.append(
                f"unusually high {name}"
            )

        elif z_value <= -2:
            descriptions.append(
                f"unusually low {name}"
            )

        elif z_value > 0:
            descriptions.append(
                f"higher-than-usual {name}"
            )

        elif z_value < 0:
            descriptions.append(
                f"lower-than-usual {name}"
            )

        else:
            descriptions.append(
                f"unusual {name}"
            )

    if len(descriptions) == 1:

        explanation = (
            f"{row['user']} showed "
            f"{descriptions[0]} compared with their "
            f"historical behavior."
        )

    elif len(descriptions) == 2:

        explanation = (
            f"{row['user']} showed "
            f"{descriptions[0]} and "
            f"{descriptions[1]} compared with their "
            f"historical behavior."
        )

    else:

        explanation = (
            f"{row['user']} showed "
            f"{descriptions[0]}, "
            f"{descriptions[1]}, and "
            f"{descriptions[2]} compared with their "
            f"historical behavior."
        )

    return explanation


# ---------------------------------------------------------
# 6. Generate explanations
# ---------------------------------------------------------
print("\nGenerating explanations...")

merged["plain_english_explanation"] = merged.apply(
    generate_explanation,
    axis=1
)


# ---------------------------------------------------------
# 7. Add alert rank
# ---------------------------------------------------------
merged = merged.sort_values(
    "ensemble_score",
    ascending=False
).reset_index(drop=True)

merged["alert_rank"] = (
    merged.index + 1
)


# ---------------------------------------------------------
# 8. Save final explanations
# ---------------------------------------------------------
output_columns = [
    "alert_rank",
    "user",
    "day",
    "ensemble_score",
    "personalized_if_normalized",
    "lstm_anomaly_score",
    "plain_english_explanation"
]

merged[output_columns].to_csv(
    OUTPUT_FILE,
    index=False
)


# ---------------------------------------------------------
# 9. Verification
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("ALERT EXPLANATIONS COMPLETE")
print("=" * 60)

print("\nTotal alerts explained:", len(merged))

print(
    "Missing explanations:",
    merged["plain_english_explanation"].isna().sum()
)

print("\nSample explanations:")

print(
    merged[
        [
            "alert_rank",
            "user",
            "day",
            "ensemble_score",
            "plain_english_explanation"
        ]
    ].head(10).to_string(index=False)
)

print("\nResults saved to:")
print(OUTPUT_FILE)