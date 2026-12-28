from pathlib import Path
import json
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data/processed/ml_training/results"
METRICS_FILE = RESULTS / "flood_metrics.json"
IMPORTANCE_FILE = RESULTS / "flood_feature_importance.csv"
MODEL_FILE = ROOT / "ml/models/flood_random_forest.joblib"

st.set_page_config(page_title="GeoAI AI Agent", page_icon="🤖", layout="wide")

st.title("🤖 GeoAI – AI Agent")
st.caption("Sri Lanka | GIS + Machine Learning Research Assistant")

metrics = {}
importance = pd.DataFrame()
model_available = MODEL_FILE.exists()

if METRICS_FILE.exists():
    try:
        metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    except Exception:
        metrics = {}

if IMPORTANCE_FILE.exists():
    try:
        importance = pd.read_csv(IMPORTANCE_FILE)
    except Exception:
        importance = pd.DataFrame()


def find_metric(*names):
    for name in names:
        value = metrics.get(name)
        if isinstance(value, (int, float)):
            return value
    return None


def answer_question(question):
    q = question.lower()

    if any(x in q for x in ["hello", "hi"]):
        return (
            "Hello! I am the GeoAI Research Assistant. "
            "Ask me about Flood ML results, GIS analysis, or project datasets."
        )

    if any(x in q for x in [
        "accuracy", "recall", "precision", "f1",
        "roc", "performance", "metric"
    ]):
        if not metrics:
            return "Flood model metrics are currently unavailable."

        labels = [
            ("Accuracy", ("accuracy",)),
            ("Balanced Accuracy", ("balanced_accuracy",)),
            ("Precision", ("precision",)),
            ("Recall", ("recall",)),
            ("F1 Score", ("f1_score", "f1")),
            ("ROC-AUC", ("roc_auc", "roc_auc_score"))
        ]

        lines = ["Flood Random Forest – Spatial Holdout Test Results:"]

        for label, keys in labels:
            value = find_metric(*keys)
            if value is not None:
                lines.append(f"- {label}: {value * 100:.2f}%")

        lines.append(
            "Note: This is a historical-event classification model, "
            "not a live flood forecast."
        )

        return "\n".join(lines)

    if any(x in q for x in ["feature", "importance", "predictor"]):
        if importance.empty:
            return "Feature importance data is currently unavailable."

        return (
            "Flood model feature importance:\n"
            + importance.to_string(index=False)
        )

    if any(x in q for x in ["model", "random forest", "trained", "training"]):
        if model_available and metrics:
            return (
                "The Flood Random Forest model has been trained. "
                "Its metrics and feature importance are connected to this assistant. "
                "However, it is not yet running as a live prediction service."
            )

        return "Flood Random Forest model files are not fully available."

    if "landslide" in q:
        return (
            "The GeoAI project contains landslide hazard raster data. "
            "However, a validated Landslide ML model requires independent "
            "historical landslide inventory data and sufficient predictors."
        )

    if "flood" in q:
        return (
            "The GeoAI project includes the UNESCO Ditwah flood raster and "
            "historical flood samples from 2003, 2007, 2008, 2010 and 2014. "
            "An exploratory Random Forest model has been trained using these samples. "
            "It is not a live flood forecast."
        )

    if any(x in q for x in ["rain", "rainfall"]):
        return (
            "The project uses CHIRPS monthly rainfall data. "
            "These are monthly rainfall totals, not daily measurements "
            "or live forecasts."
        )

    if any(x in q for x in ["data", "dataset", "source"]):
        return (
            "Project datasets include Sri Lanka district boundaries, UNESCO Ditwah "
            "flood and landslide rasters, Copernicus DEM, derived slope, HydroRIVERS, "
            "river distance and CHIRPS monthly rainfall."
        )

    if any(x in q for x in ["gis", "map", "spatial"]):
        return (
            "GeoAI combines GIS, remote sensing and machine learning "
            "to analyse flood and landslide hazard data in Sri Lanka."
        )

    return (
        "I can currently answer questions about project data and saved Flood ML results. "
        "Try asking about flood accuracy, recall, feature importance, "
        "landslide data or rainfall."
    )



# LANDSLIDE_ASSISTANT_INTEGRATION

LANDSLIDE_METRICS_FILE = RESULTS / "landslide_metrics.json"
LANDSLIDE_IMPORTANCE_FILE = RESULTS / "landslide_feature_importance.csv"
LANDSLIDE_MODEL_FILE = ROOT / "ml/models/landslide_random_forest.joblib"

try:
    landslide_metrics = json.loads(
        LANDSLIDE_METRICS_FILE.read_text(encoding="utf-8")
    ) if LANDSLIDE_METRICS_FILE.exists() else {}
except Exception:
    landslide_metrics = {}

try:
    landslide_importance = pd.read_csv(
        LANDSLIDE_IMPORTANCE_FILE
    ) if LANDSLIDE_IMPORTANCE_FILE.exists() else pd.DataFrame()
except Exception:
    landslide_importance = pd.DataFrame()

landslide_model_available = LANDSLIDE_MODEL_FILE.exists()

original_answer_question = answer_question

def answer_question(question):
    q = question.lower()

    # FLOOD_LANDSLIDE_COMPARISON
    if any(x in q for x in ["compare", "comparison", "versus", " vs "]):
        labels = [
            ("Accuracy", "accuracy"),
            ("Balanced Accuracy", "balanced_accuracy"),
            ("Precision", "precision"),
            ("Recall", "recall"),
            ("F1 Score", "f1_score"),
            ("ROC-AUC", "roc_auc")
        ]

        lines = [
            "## Flood vs Landslide Model Comparison",
            "",
            "| Metric | Flood | Landslide |",
            "|---|---:|---:|"
        ]

        for label, key in labels:
            flood_value = metrics.get(key)
            landslide_value = landslide_metrics.get(key)

            flood_text = (
                f"{flood_value * 100:.2f}%"
                if isinstance(flood_value, (int, float)) else "N/A"
            )
            landslide_text = (
                f"{landslide_value * 100:.2f}%"
                if isinstance(landslide_value, (int, float)) else "N/A"
            )

            lines.append(
                f"| {label} | {flood_text} | {landslide_text} |"
            )

        lines.extend([
            "",
            "**Important interpretation:** These models use different "
            "datasets and label definitions. Their scores should not be "
            "treated as a direct fair performance competition.",
            "",
            "Flood is based on historical flood-event samples. "
            "Landslide compares historical landslide polygons with "
            "NSDI low-hazard proxy polygons. Neither model is a live forecast."
        ])

        return "\n".join(lines)

    if "landslide" in q:
        if any(x in q for x in [
            "accuracy", "recall", "precision", "f1",
            "roc", "performance", "metric", "score"
        ]):
            if not landslide_metrics:
                return "Landslide model metrics are unavailable."

            labels = [
                ("Accuracy", "accuracy"),
                ("Balanced Accuracy", "balanced_accuracy"),
                ("Precision", "precision"),
                ("Recall", "recall"),
                ("F1 Score", "f1_score"),
                ("ROC-AUC", "roc_auc")
            ]

            lines = ["Landslide Random Forest ? Spatial Holdout Results:"]

            for label, key in labels:
                value = landslide_metrics.get(key)
                if isinstance(value, (int, float)):
                    lines.append(f"- {label}: {value * 100:.2f}%")

            lines.append(
                "Note: Historical landslide polygons are compared with "
                "NSDI low-hazard proxy polygons. These are not independently "
                "verified absence records. This is an exploratory model, "
                "not a validated live prediction."
            )
            return "\n".join(lines)

        if any(x in q for x in ["feature", "importance", "predictor"]):
            if landslide_importance.empty:
                return "Landslide feature importance is unavailable."
            return (
                "Landslide model feature importance:\n"
                + landslide_importance.to_string(index=False)
            )

        if any(x in q for x in ["model", "trained", "training", "status"]):
            if landslide_model_available and landslide_metrics:
                return (
                    "The Landslide Random Forest model is trained. "
                    "Its metrics and feature importance are connected. "
                    "It is not a live prediction service."
                )
            return "Landslide model files are not fully available."

        return (
            "The project includes an exploratory Landslide Random Forest "
            "model using elevation, slope and river distance. "
            "Its labels include NSDI low-hazard proxy polygons."
        )

    if any(x in q for x in ["both models", "all models", "two models"]):
        return (
            f"Flood model: {'Trained' if model_available and metrics else 'Not available'}\n"
            f"Landslide model: {'Trained' if landslide_model_available and landslide_metrics else 'Not available'}"
        )

    return original_answer_question(question)

st.success(
    "Flood: " + ("Trained" if model_available and metrics else "Unavailable")
    + " | Landslide: "
    + ("Trained" if landslide_model_available and landslide_metrics else "Unavailable")
)

st.info(
    "This is a local research assistant connected to GeoAI project files. "
    "It does not currently use an external generative AI API."
)

if model_available and metrics:
    st.success("Flood Random Forest: Trained | ML Results Connected")
else:
    st.warning("Flood model results are not fully available.")

if "geoai_chat" not in st.session_state:
    st.session_state.geoai_chat = []

for item in st.session_state.geoai_chat:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])

question = st.chat_input(
    "Ask about Flood ML, Landslide, GIS data or model results..."
)

if question:
    st.session_state.geoai_chat.append(
        {"role": "user", "content": question}
    )

    response = answer_question(question)

    st.session_state.geoai_chat.append(
        {"role": "assistant", "content": response}
    )

    st.rerun()

with st.sidebar:
    st.subheader("GeoAI Data Connection")

    st.write(
        "Flood model:",
        "Connected" if model_available else "Not available"
    )

    st.write(
        "Metrics:",
        "Connected" if metrics else "Not available"
    )

    st.write(
        "Feature importance:",
        "Connected" if not importance.empty else "Not available"
    )

    if st.button("Clear conversation"):
        st.session_state.geoai_chat = []
        st.rerun()

st.caption("GeoAI Sri Lanka | GIS + Remote Sensing + Machine Learning")
