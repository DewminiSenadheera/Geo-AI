"""Train a baseline spatially held-out classifier from a prepared CSV.

Required columns:
  feature columns: numeric predictor fields
  label: 1 = documented occurrence; 0 = defensible background/non-occurrence
  spatial_block: spatial group ID used for holdout

Do not use arbitrary pixels outside an event footprint as negatives.
"""
from pathlib import Path
import argparse, json
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, roc_auc_score
import joblib

ROOT = Path(__file__).resolve().parents[1]
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--label", default="label")
    ap.add_argument("--group", default="spatial_block")
    ap.add_argument("--hazard", choices=["flood","landslide"], required=True)
    args = ap.parse_args()
    df = pd.read_csv(args.csv)
    if args.label not in df or args.group not in df:
        raise SystemExit("CSV must contain label and spatial_block columns.")
    features = [c for c in df.select_dtypes(include="number").columns if c != args.label]
    if not features:
        raise SystemExit("No numeric predictor columns found.")
    df = df.dropna(subset=[args.label,args.group])
    if df[args.label].nunique() != 2:
        raise SystemExit("Need both label classes 0 and 1.")
    X, y, groups = df[features], df[args.label].astype(int), df[args.group]
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train, test = next(split.split(X,y,groups))
    if y.iloc[train].nunique() < 2 or y.iloc[test].nunique() < 2:
        raise SystemExit("Spatial split did not contain both classes in train and test. Revise blocks/sampling.")
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=42, n_jobs=-1))
    ])
    model.fit(X.iloc[train],y.iloc[train])
    pred = model.predict(X.iloc[test])
    proba = model.predict_proba(X.iloc[test])[:,1]
    metrics = {
        "hazard": args.hazard,
        "features": features,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "accuracy": float(accuracy_score(y.iloc[test],pred)),
        "f1": float(f1_score(y.iloc[test],pred)),
        "roc_auc": float(roc_auc_score(y.iloc[test],proba)),
        "confusion_matrix": confusion_matrix(y.iloc[test],pred).tolist(),
        "classification_report": classification_report(y.iloc[test],pred,output_dict=True),
        "validation": "GroupShuffleSplit by spatial_block"
    }
    out = ROOT / "models"; out.mkdir(exist_ok=True)
    joblib.dump({"model":model,"features":features},out/f"{args.hazard}_rf.joblib")
    (out/f"{args.hazard}_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print(json.dumps(metrics,indent=2))
if __name__ == "__main__":
    main()
