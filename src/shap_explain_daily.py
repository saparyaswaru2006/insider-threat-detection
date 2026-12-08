import pandas as pd
import numpy as np
import shap
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

INPUT_FILE = "data/peer_normalized_features.csv"
OUTPUT_FILE = "data/shap_daily_feature_importance.csv"

print("=" * 60)
print("SHAP EXPLAINABILITY — DAILY ISOLATION FOREST")
print("=" * 60)

# ---------------------------------------------------------
# 1. Load daily features
# ---------------------------------------------------------
print("\nLoading daily features...")

df = pd.read_csv(INPUT_FILE)

print("Input shape:", df.shape)

# Keep identifiers separately
ids = df[["user", "day"]].copy()

# Remove non-ML columns
X = df.drop(columns=["user", "day"]).copy()

# Safety checks
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(0)

print("ML feature shape:", X.shape)
print("Missing values:", X.isna().sum().sum())

# ---------------------------------------------------------
# 2. Standardize features
# ---------------------------------------------------------
print("\nStandardizing features...")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Scaled shape:", X_scaled.shape)

# ---------------------------------------------------------
# 3. Train the same Isolation Forest configuration
# ---------------------------------------------------------
print("\nTraining Isolation Forest...")

model = IsolationForest(
    n_estimators=300,
    contamination=0.05,
    random_state=42,
    n_jobs=-1
)

model.fit(X_scaled)

print("Isolation Forest trained.")

# ---------------------------------------------------------
# 4. Select a manageable sample for SHAP
# ---------------------------------------------------------
# SHAP on all 330k rows can be unnecessarily expensive.
# We use a representative random sample.

sample_size = min(5000, len(X_scaled))

rng = np.random.default_rng(42)
sample_indices = rng.choice(
    len(X_scaled),
    size=sample_size,
    replace=False
)

X_sample = X_scaled[sample_indices]

print("\nSHAP sample size:", len(X_sample))

# ---------------------------------------------------------
# 5. Create SHAP explainer
# ---------------------------------------------------------
print("\nCreating SHAP explainer...")

explainer = shap.TreeExplainer(model)

print("Calculating SHAP values...")

shap_values = explainer.shap_values(X_sample)

# ---------------------------------------------------------
# 6. Calculate global feature importance
# ---------------------------------------------------------
mean_abs_shap = np.abs(shap_values).mean(axis=0)

importance = pd.DataFrame({
    "feature": X.columns,
    "mean_abs_shap": mean_abs_shap
})

importance = importance.sort_values(
    "mean_abs_shap",
    ascending=False
).reset_index(drop=True)

# ---------------------------------------------------------
# 7. Save results
# ---------------------------------------------------------
importance.to_csv(
    OUTPUT_FILE,
    index=False
)

# ---------------------------------------------------------
# 8. Display results
# ---------------------------------------------------------
print("\n" + "=" * 60)
print("TOP 15 FEATURES BY SHAP IMPORTANCE")
print("=" * 60)

print(
    importance.head(15).to_string(index=False)
)

print("\nSHAP analysis complete.")

print("\nResults saved to:")
print(OUTPUT_FILE)