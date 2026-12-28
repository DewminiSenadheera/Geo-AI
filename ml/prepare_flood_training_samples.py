from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize

ROOT = Path(".")
OUT = ROOT / "data/processed/ml_training"
OUT.mkdir(parents=True, exist_ok=True)

BASE = ROOT / "data/processed/environmental/ml_predictors"

EVENTS = [
    {
        "id": "May_2003",
        "file": "Max_flood_EventMay2003.gpkg",
        "rain": ["rainfall_2003_05_001deg.tif"]
    },
    {
        "id": "Dec_2007",
        "file": "Max_flood_EventDec2007.gpkg",
        "rain": ["rainfall_2007_12_001deg.tif"]
    },
    {
        "id": "NovDec_2008",
        "file": "Max_flood_EventNovDec2008.gpkg",
        "rain": [
            "rainfall_2008_11_001deg.tif",
            "rainfall_2008_12_001deg.tif"
        ]
    },
    {
        "id": "May_2010",
        "file": "Max_flood_EventMay2010.gpkg",
        "rain": ["rainfall_2010_05_001deg.tif"]
    },
    {
        "id": "Dec_2014",
        "file": "Max_flood_EventDec2014.gpkg",
        "rain": ["rainfall_2014_12_001deg.tif"]
    }
]

MAX_PER_CLASS_EVENT = 8000
RANDOM_SEED = 42
NODATA = -9999.0

print("=" * 70)
print("GEOAI - FLOOD TRAINING SAMPLE PREPARATION")
print("=" * 70)

# Read common predictor grid.
predictor_files = {
    "elevation": BASE / "elevation_srilanka_001deg.tif",
    "slope": BASE / "slope_srilanka_001deg.tif",
    "river_distance_m": BASE / "river_distance_srilanka_001deg.tif"
}

for name, path in predictor_files.items():
    if not path.exists():
        raise FileNotFoundError(f"Missing predictor: {path}")

with rasterio.open(predictor_files["elevation"]) as src:
    profile = src.profile.copy()
    transform = src.transform
    crs = src.crs
    height, width = src.height, src.width
    elevation = src.read(1).astype("float32")
    elevation_nodata = src.nodata

def read_predictor(path):
    with rasterio.open(path) as src:
        if (
            src.width != width
            or src.height != height
            or src.transform != transform
            or src.crs != crs
        ):
            raise ValueError(f"Predictor grid mismatch: {path}")
        arr = src.read(1).astype("float32")
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        return arr

if elevation_nodata is not None:
    elevation[elevation == elevation_nodata] = np.nan

predictors = {
    "elevation_m": elevation,
    "slope_degrees": read_predictor(predictor_files["slope"]),
    "river_distance_m": read_predictor(predictor_files["river_distance_m"])
}

# Cell-centre coordinates.
rows, cols = np.indices((height, width))
xs = transform.c + (cols + 0.5) * transform.a
ys = transform.f + (rows + 0.5) * transform.e

rng = np.random.default_rng(RANDOM_SEED)
all_samples = []

for event in EVENTS:
    print("\nProcessing:", event["id"])

    matches = list((ROOT / "data/processed/world_bank_flood_clean").rglob(event["file"]))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one file named {event['file']}, found {len(matches)}"
        )
    gpkg = matches[0]
    if not gpkg.exists():
        raise FileNotFoundError(f"Missing event file: {gpkg}")

    gdf = gpd.read_file(gpkg)

    if "class_name" not in gdf.columns:
        raise ValueError(f"class_name missing in {gpkg.name}")

    if gdf.crs is None:
        raise ValueError(f"CRS missing in {gpkg.name}")

    gdf = gdf.to_crs(crs)
    classes = gdf["class_name"].fillna("").astype(str).str.strip().str.lower()

    positive = gdf.loc[classes == "(flood) water"]
    negative = gdf.loc[classes == "land (no water)"]

    if positive.empty or negative.empty:
        raise ValueError(f"Missing positive or negative class in {gpkg.name}")

    positive_mask = rasterize(
        [(geom, 1) for geom in positive.geometry if geom is not None and not geom.is_empty],
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype="uint8"
    ).astype(bool)

    negative_mask = rasterize(
        [(geom, 1) for geom in negative.geometry if geom is not None and not geom.is_empty],
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype="uint8"
    ).astype(bool)

    # Exclude ambiguous cells where both classes overlap.
    ambiguous = positive_mask & negative_mask
    positive_mask[ambiguous] = False
    negative_mask[ambiguous] = False

    rain_arrays = []
    for rain_name in event["rain"]:
        rain_path = BASE / rain_name
        if not rain_path.exists():
            raise FileNotFoundError(f"Missing rainfall predictor: {rain_path}")
        rain_arrays.append(read_predictor(rain_path))

    # For Nov-Dec 2008 use the sum of the two monthly rainfall totals.
    rainfall = np.sum(np.stack(rain_arrays), axis=0)

    predictors["rainfall_mm"] = rainfall

    valid = np.ones((height, width), dtype=bool)
    for arr in predictors.values():
        valid &= np.isfinite(arr)
        valid &= arr != NODATA

    positive_mask &= valid
    negative_mask &= valid

    event_frames = []

    for label, mask in [(1, positive_mask), (0, negative_mask)]:
        indices = np.flatnonzero(mask)
        available = len(indices)

        if available == 0:
            print(f"WARNING: no valid samples for class {label}")
            continue

        chosen = rng.choice(
            indices,
            size=min(available, MAX_PER_CLASS_EVENT),
            replace=False
        )

        r, c = np.unravel_index(chosen, (height, width))

        frame = pd.DataFrame({
            "event_id": event["id"],
            "label": label,
            "longitude": xs[r, c],
            "latitude": ys[r, c],
            "elevation_m": predictors["elevation_m"][r, c],
            "slope_degrees": predictors["slope_degrees"][r, c],
            "river_distance_m": predictors["river_distance_m"][r, c],
            "rainfall_mm": predictors["rainfall_mm"][r, c]
        })

        event_frames.append(frame)

        print(
            f"Class {label}: available={available:,}, "
            f"selected={len(frame):,}"
        )

    if event_frames:
        event_df = pd.concat(event_frames, ignore_index=True)

        # Spatial block is for grouped validation only.
        # It must NOT be used as a model predictor.
        block_x = np.floor(event_df["longitude"] / 0.2).astype(int)
        block_y = np.floor(event_df["latitude"] / 0.2).astype(int)
        event_df["spatial_block"] = (
            block_x.astype(str) + "_" + block_y.astype(str)
        )

        all_samples.append(event_df)

    predictors.pop("rainfall_mm", None)

if not all_samples:
    raise RuntimeError("No training samples were created.")

result = pd.concat(all_samples, ignore_index=True)

result = result.replace([np.inf, -np.inf], np.nan)
result = result.dropna()

output_file = OUT / "flood_training_samples.csv"
result.to_csv(output_file, index=False)

print("\n" + "=" * 70)
print("FLOOD SAMPLE PREPARATION COMPLETED")
print("=" * 70)
print("Total samples:", f"{len(result):,}")
print("\nClass counts:")
print(result["label"].value_counts().sort_index().to_string())
print("\nEvent counts:")
print(result.groupby(["event_id", "label"]).size().to_string())
print("\nUnique spatial blocks:", result["spatial_block"].nunique())
print("\nPredictor columns:")
print("elevation_m, slope_degrees, river_distance_m, rainfall_mm")
print("\nSaved:", output_file.resolve())
print("=" * 70)
