from pathlib import Path
import json
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data/processed/ml_training/results"
MODEL = ROOT / "ml/models/flood_random_forest.joblib"
METRICS = RESULTS / "flood_metrics.json"
IMPORTANCE = RESULTS / "flood_feature_importance.csv"
MATRIX = RESULTS / "flood_confusion_matrix.csv"

st.set_page_config(page_title="Flood ML Dashboard", page_icon="🌊", layout="wide")
st.title("🌊 Flood Machine Learning Dashboard")
st.caption("Sri Lanka | Historical Flood Classification")

required = [MODEL, METRICS, IMPORTANCE, MATRIX]
missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]

if missing:
    st.error("Missing model files: " + ", ".join(missing))
    st.stop()

with open(METRICS, encoding="utf-8") as f:
    metrics = json.load(f)

st.success("Trained Flood Random Forest model loaded.")

def get_metric(*keys):
    for key in keys:
        value = metrics.get(key)
        if isinstance(value, (int, float)):
            return value
    return None

st.subheader("Spatial Holdout Test Performance")

metric_items = [
    ("Accuracy", ("accuracy",)),
    ("Balanced Accuracy", ("balanced_accuracy",)),
    ("ROC-AUC", ("roc_auc", "roc_auc_score")),
    ("Precision", ("precision",)),
    ("Recall", ("recall",)),
    ("F1 Score", ("f1_score", "f1")),
]

cols = st.columns(3)
for i, (label, keys) in enumerate(metric_items):
    value = get_metric(*keys)
    cols[i % 3].metric(label, f"{value * 100:.2f}%" if value is not None else "N/A")

st.divider()
left, right = st.columns(2)

with left:
    st.subheader("Feature Importance")
    importance = pd.read_csv(IMPORTANCE)
    if len(importance.columns) >= 2:
        importance = importance.set_index(importance.columns[0])
        numeric = importance.select_dtypes(include="number")
        if not numeric.empty:
            st.bar_chart(numeric.iloc[:, 0])
    st.dataframe(pd.read_csv(IMPORTANCE), use_container_width=True, hide_index=True)

with right:
    st.subheader("Confusion Matrix")
    matrix = pd.read_csv(MATRIX)
    st.dataframe(matrix, use_container_width=True, hide_index=True)

st.divider()
st.subheader("Training Information")

a, b, c = st.columns(3)
train_count = get_metric("training_samples", "train_samples")
test_count = get_metric("testing_samples", "test_samples")
train_blocks = get_metric("training_spatial_blocks", "train_spatial_blocks")
test_blocks = get_metric("testing_spatial_blocks", "test_spatial_blocks")

a.metric("Training Samples", f"{int(train_count):,}" if train_count is not None else "See report")
b.metric("Test Samples", f"{int(test_count):,}" if test_count is not None else "See report")
c.metric("Spatial Blocks", int(train_blocks + test_blocks) if train_blocks is not None and test_blocks is not None else "Spatial split")

st.write("**Algorithm:** Random Forest Classifier")
st.write("**Validation:** Spatial GroupShuffleSplit")
st.write("**Predictors:** Elevation, slope, river distance and rainfall")

st.warning(
    "Research limitation: Flood recall is currently low. "
    "This is an exploratory historical-event classification model, "
    "not a live flood forecast or a nationally validated susceptibility model."
)

with st.expander("Model details and limitations"):
    st.write("Training events: 2003, 2007, 2008, 2010 and 2014.")
    st.write("Spatial blocks were separated between training and testing.")
    st.write("Rainfall predictors represent monthly CHIRPS rainfall totals.")

st.caption("GeoAI – GIS + Machine Learning | Sri Lanka")
