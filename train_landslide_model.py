
import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

data_path = Path(
    "data/processed/ml_training/landslide_training_samples.csv"
)

df = pd.read_csv(data_path)

features = [
    "elevation_m",
    "slope_degrees",
    "river_distance_m"
]

X = df[features]
y = df["label"]
groups = df["spatial_block"]

splitter = GroupShuffleSplit(
    n_splits=100,
    test_size=0.25,
    random_state=42
)

for train_idx, test_idx in splitter.split(X, y, groups):
    if (
        y.iloc[train_idx].nunique() == 2
        and y.iloc[test_idx].nunique() == 2
    ):
        break
else:
    raise ValueError("Could not create valid spatial split.")

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Training spatial blocks:", groups.iloc[train_idx].nunique())
print("Testing spatial blocks:", groups.iloc[test_idx].nunique())

model = RandomForestClassifier(
    n_estimators=400,
    max_depth=18,
    min_samples_leaf=3,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

print("\nTraining Landslide Random Forest...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

metrics = {
    "accuracy": float(accuracy_score(y_test, predictions)),
    "balanced_accuracy": float(
        balanced_accuracy_score(y_test, predictions)
    ),
    "precision": float(
        precision_score(y_test, predictions, zero_division=0)
    ),
    "recall": float(
        recall_score(y_test, predictions, zero_division=0)
    ),
    "f1_score": float(
        f1_score(y_test, predictions, zero_division=0)
    ),
    "roc_auc": float(roc_auc_score(y_test, probabilities)),
    "training_samples": len(X_train),
    "testing_samples": len(X_test),
    "features": features,
    "validation": "Spatial GroupShuffleSplit",
    "label_note": (
        "Historical landslide polygons vs NSDI low-hazard "
        "proxy polygons; not independently verified absence data."
    )
}

importance = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

output_dir = Path("ml/models")
results_dir = Path("data/processed/ml_training/results")

output_dir.mkdir(parents=True, exist_ok=True)
results_dir.mkdir(parents=True, exist_ok=True)

joblib.dump(model, output_dir / "landslide_random_forest.joblib")

with open(results_dir / "landslide_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

importance.to_csv(
    results_dir / "landslide_feature_importance.csv",
    index=False
)

pd.DataFrame(
    confusion_matrix(y_test, predictions),
    index=["Actual 0", "Actual 1"],
    columns=["Predicted 0", "Predicted 1"]
).to_csv(results_dir / "landslide_confusion_matrix.csv")

print("\nLANDSLIDE MODEL TRAINED SUCCESSFULLY")
print("\nModel Metrics:")

for name, value in metrics.items():
    if isinstance(value, float):
        print(f"{name}: {value:.4f}")
    else:
        print(f"{name}: {value}")

print("\nFeature Importance:")
print(importance.to_string(index=False))

print("\nModel saved:", output_dir / "landslide_random_forest.joblib")
print("Results saved:", results_dir)
