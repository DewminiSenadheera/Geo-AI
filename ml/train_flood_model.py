from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

ROOT = Path(".")
DATA = ROOT / "data/processed/ml_training/flood_training_samples.csv"
MODEL_DIR = ROOT / "ml/models"
REPORT_DIR = ROOT / "data/processed/ml_training/results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "elevation_m",
    "slope_degrees",
    "river_distance_m",
    "rainfall_mm"
]

print("=" * 70)
print("GEOAI - FLOOD RANDOM FOREST TRAINING")
print("=" * 70)

if not DATA.exists():
    raise FileNotFoundError(DATA)

df = pd.read_csv(DATA)
df = df.replace([np.inf, -np.inf], np.nan).dropna(
    subset=FEATURES + ["label", "spatial_block"]
)

X = df[FEATURES]
y = df["label"].astype(int)
groups = df["spatial_block"].astype(str)

if set(y.unique()) != {0, 1}:
    raise ValueError("Training data must contain both labels 0 and 1.")

print("Samples:", f"{len(df):,}")
print("Flood samples:", int((y == 1).sum()))
print("Non-flood samples:", int((y == 0).sum()))
print("Spatial blocks:", groups.nunique())

# Find a spatial split with both classes in train and test.
split = None

for seed in range(100):
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=seed
    )

    train_idx, test_idx = next(splitter.split(X, y, groups))

    if (
        y.iloc[train_idx].nunique() == 2
        and y.iloc[test_idx].nunique() == 2
    ):
        split = (train_idx, test_idx, seed)
        break

if split is None:
    raise RuntimeError(
        "Could not create a valid spatial holdout containing both classes."
    )

train_idx, test_idx, split_seed = split

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

train_blocks = set(groups.iloc[train_idx])
test_blocks = set(groups.iloc[test_idx])

if train_blocks.intersection(test_blocks):
    raise RuntimeError("Spatial leakage detected between train and test.")

print("\nSpatial split seed:", split_seed)
print("Training samples:", f"{len(train_idx):,}")
print("Testing samples:", f"{len(test_idx):,}")
print("Training blocks:", len(train_blocks))
print("Testing blocks:", len(test_blocks))

model = RandomForestClassifier(
    n_estimators=400,
    max_depth=18,
    min_samples_leaf=3,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

print("\nTraining Random Forest...")
model.fit(X_train, y_train)

pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, 1]

metrics = {
    "model": "RandomForestClassifier",
    "validation": "GroupShuffleSplit using 0.2-degree spatial blocks",
    "split_seed": int(split_seed),
    "training_samples": int(len(train_idx)),
    "testing_samples": int(len(test_idx)),
    "training_spatial_blocks": int(len(train_blocks)),
    "testing_spatial_blocks": int(len(test_blocks)),
    "features": FEATURES,
    "accuracy": float(accuracy_score(y_test, pred)),
    "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
    "precision": float(precision_score(y_test, pred, zero_division=0)),
    "recall": float(recall_score(y_test, pred, zero_division=0)),
    "f1_score": float(f1_score(y_test, pred, zero_division=0)),
    "roc_auc": float(roc_auc_score(y_test, prob))
}

model_path = MODEL_DIR / "flood_random_forest.joblib"
joblib.dump(model, model_path)

with open(REPORT_DIR / "flood_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

importance = pd.DataFrame({
    "feature": FEATURES,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

importance.to_csv(
    REPORT_DIR / "flood_feature_importance.csv",
    index=False
)

pd.DataFrame(
    confusion_matrix(y_test, pred, labels=[0, 1]),
    index=["Actual_NonFlood", "Actual_Flood"],
    columns=["Predicted_NonFlood", "Predicted_Flood"]
).to_csv(REPORT_DIR / "flood_confusion_matrix.csv")

test_results = df.iloc[test_idx][
    ["event_id", "label", "spatial_block", "longitude", "latitude"]
].copy()

test_results["predicted_label"] = pred
test_results["flood_probability"] = prob

test_results.to_csv(
    REPORT_DIR / "flood_test_predictions.csv",
    index=False
)

print("\n" + "=" * 70)
print("SPATIAL TEST RESULTS")
print("=" * 70)

for key in [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc"
]:
    print(f"{key.replace('_', ' ').title()}: {metrics[key]:.4f}")

print("\nClassification report:")
print(classification_report(
    y_test,
    pred,
    target_names=["Non-Flood", "Flood"],
    zero_division=0
))

print("Feature importance:")
print(importance.to_string(index=False))

print("\nModel saved:", model_path.resolve())
print("Metrics saved:", (REPORT_DIR / "flood_metrics.json").resolve())
print("Confusion matrix saved.")
print("Test predictions saved.")

print("\nIMPORTANT:")
print("This is an exploratory historical-event classification model.")
print("It is NOT a live flood forecast or independently validated")
print("national flood susceptibility model.")
print("=" * 70)
