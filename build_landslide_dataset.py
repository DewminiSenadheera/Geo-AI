
import geopandas as gpd
import rasterio
import numpy as np
import pandas as pd
from pathlib import Path

gpkg = Path("data/raw/landslide_inventory/landslide_inventory.gpkg")
base = Path("data/processed/environmental/ml_predictors")

rasters = {
    "elevation_m": base / "elevation_srilanka_001deg.tif",
    "slope_degrees": base / "slope_srilanka_001deg.tif",
    "river_distance_m": base / "river_distance_srilanka_001deg.tif"
}

def extract_cells(where, label):
    gdf = gpd.read_file(
        gpkg,
        layer="landslide_inventory",
        where=where
    )

    points = gdf.geometry.representative_point()
    coords = [(p.x, p.y) for p in points]

    with rasterio.open(rasters["elevation_m"]) as src:
        indices = [src.index(x, y) for x, y in coords]

    df = pd.DataFrame({
        "row": [i[0] for i in indices],
        "col": [i[1] for i in indices],
        "longitude": [p.x for p in points],
        "latitude": [p.y for p in points],
        "label": label
    })

    for name, path in rasters.items():
        with rasterio.open(path) as src:
            values = np.ma.vstack(
                list(src.sample(coords, masked=True))
            )
            df[name] = np.asarray(values.filled(np.nan))[:, 0]

    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df.drop_duplicates(["row", "col"])

    return df


print("Extracting historical landslide cells...")
positive = extract_cells('"range" = 200', 1)

print("Extracting low-hazard cells...")
negative = extract_cells('"range" = 1', 0)

positive_cells = set(zip(positive["row"], positive["col"]))

negative = negative[
    ~negative.apply(
        lambda r: (r["row"], r["col"]) in positive_cells,
        axis=1
    )
]

n = min(len(positive), len(negative))

if n < 100:
    raise ValueError("Insufficient unique raster cells.")

negative = negative.sample(n=n, random_state=42)

df = pd.concat([positive, negative], ignore_index=True)

df["spatial_block"] = (
    (df["row"] // 10).astype(str)
    + "_"
    + (df["col"] // 10).astype(str)
)

output = Path(
    "data/processed/ml_training/landslide_training_samples.csv"
)

output.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output, index=False)

print("\nLANDSLIDE DATASET CREATED")
print("Total samples:", len(df))
print("\nClass counts:")
print(df["label"].value_counts().to_string())
print("\nUnique raster cells:",
      df[["row", "col"]].drop_duplicates().shape[0])
print("Spatial blocks:", df["spatial_block"].nunique())
print("\nSaved:", output)
