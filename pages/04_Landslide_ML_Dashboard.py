from pathlib import Path
import streamlit as st
import rasterio

ROOT = Path(__file__).resolve().parents[1]
RASTER = ROOT / "data/raw/unesco_ditwah/landslide_raster.tif"
MODEL = ROOT / "ml/models/landslide_random_forest.joblib"
METRICS = ROOT / "data/processed/ml_training/results/landslide_metrics.json"

st.set_page_config(
    page_title="Landslide ML Dashboard | GeoAI",
    page_icon="⛰️",
    layout="wide"
)

st.title("⛰️ Landslide Machine Learning Dashboard")
st.caption("Sri Lanka | Landslide Hazard Data and Model Development")

model_exists = MODEL.exists()
metrics_exist = METRICS.exists()
raster_exists = RASTER.exists()

col1, col2, col3 = st.columns(3)

col1.metric("Landslide Raster", "Available" if raster_exists else "Missing")
col2.metric("ML Model", "Trained" if model_exists else "Not Trained")
col3.metric("Model Metrics", "Available" if metrics_exist else "Not Available")

st.divider()

st.subheader("Landslide Data Overview")

if raster_exists:
    try:
        with rasterio.open(RASTER) as src:
            valid_pixels = 0
            min_value = None
            max_value = None

            for _, window in src.block_windows(1):
                data = src.read(1, window=window, masked=True)
                valid_pixels += data.count()

                if data.count() > 0:
                    block_min = float(data.min())
                    block_max = float(data.max())
                    min_value = block_min if min_value is None else min(min_value, block_min)
                    max_value = block_max if max_value is None else max(max_value, block_max)

            a, b = st.columns(2)
            a.metric("Raster Dimensions", f"{src.width:,} × {src.height:,}")
            b.metric("Valid Pixels", f"{valid_pixels:,}")

            st.write("**Coordinate Reference System:**", src.crs)
            st.write("**Raster Resolution:**", src.res)
            st.write("**Geographic Bounds:**", src.bounds)
            st.write("**Data Type:**", src.dtypes[0])

    except Exception as error:
        st.error(f"Could not read landslide raster: {error}")
else:
    st.error("Landslide raster was not found.")

st.divider()

st.subheader("Machine Learning Development Status")

if model_exists and metrics_exist:
    st.success("Landslide model and evaluation metrics are available.")
else:
    st.warning("Landslide Random Forest model has not been trained.")

st.markdown("""
### Planned Model Predictors

- Elevation
- Slope
- Rainfall
- Distance to rivers
- Additional geological and land-cover predictors

### Data Requirements

A reliable landslide susceptibility model requires independent landslide
inventory records, suitable non-landslide samples, and relevant environmental
predictors. A single event raster is insufficient for national-scale validation.
""")

st.info(
    "The available Ditwah landslide raster represents event-related hazard "
    "mapping. It is not a landslide susceptibility prediction or live warning."
)

st.caption("GeoAI Sri Lanka | GIS + Remote Sensing + Machine Learning")
