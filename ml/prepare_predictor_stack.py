from pathlib import Path
from contextlib import ExitStack
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.merge import merge
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.features import rasterize

ROOT = Path(".")
DISTRICTS = ROOT / "data/raw/sri_lanka_districts.geojson"
OUT = ROOT / "data/processed/environmental/ml_predictors"
OUT.mkdir(parents=True, exist_ok=True)

RESOLUTION = 0.01
NODATA = -9999.0
TARGET_CRS = "EPSG:4326"

print("=" * 65)
print("GEOAI - ENVIRONMENTAL PREDICTOR PREPARATION")
print("=" * 65)

# Sri Lanka district boundary
gdf = gpd.read_file(DISTRICTS)
if gdf.crs is None:
    gdf = gdf.set_crs(TARGET_CRS)
gdf = gdf.to_crs(TARGET_CRS)
gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]

west, south, east, north = gdf.total_bounds
width = int(np.ceil((east - west) / RESOLUTION))
height = int(np.ceil((north - south) / RESOLUTION))

transform = rasterio.transform.from_origin(
    west, north, RESOLUTION, RESOLUTION
)

print("Target CRS:", TARGET_CRS)
print("Target resolution:", RESOLUTION, "degrees")
print("Grid dimensions:", width, "x", height)

# Exact district mask on the target grid
district_shapes = [
    (geom, 1) for geom in gdf.geometry
]
mask = rasterize(
    district_shapes,
    out_shape=(height, width),
    transform=transform,
    fill=0,
    dtype="uint8",
    all_touched=False
)

def prepare_layer(files, output_path, label):
    files = sorted(files)

    if not files:
        raise FileNotFoundError(
            f"No raster files found for {label}"
        )

    print(f"\nPreparing: {label}")
    print("Source raster files:", len(files))

    with ExitStack() as stack:
        sources = []

        for path in files:
            src = stack.enter_context(rasterio.open(path))

            if src.crs is None:
                raise ValueError(f"Missing CRS: {path}")

            if src.count < 1:
                raise ValueError(f"No raster band: {path}")

            # Reproject source tiles to the common geographic CRS if needed
            if src.crs.to_string() != TARGET_CRS:
                vrt = stack.enter_context(
                    WarpedVRT(
                        src,
                        crs=TARGET_CRS,
                        resampling=Resampling.bilinear,
                        nodata=NODATA
                    )
                )
                sources.append(vrt)
            else:
                sources.append(src)

        mosaic, mosaic_transform = merge(
            sources,
            bounds=(west, south, east, north),
            res=(RESOLUTION, RESOLUTION),
            nodata=NODATA,
            dtype="float32",
            resampling=Resampling.bilinear
        )

    arr = mosaic[0].astype("float32")

    # Match exact common grid dimensions if rounding differs
    if arr.shape != (height, width):
        from rasterio.warp import reproject

        aligned = np.full(
            (height, width), NODATA, dtype="float32"
        )

        reproject(
            source=arr,
            destination=aligned,
            src_transform=mosaic_transform,
            src_crs=TARGET_CRS,
            dst_transform=transform,
            dst_crs=TARGET_CRS,
            src_nodata=NODATA,
            dst_nodata=NODATA,
            resampling=Resampling.bilinear
        )
        arr = aligned

    arr[mask == 0] = NODATA
    arr[~np.isfinite(arr)] = NODATA

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "float32",
        "crs": TARGET_CRS,
        "transform": transform,
        "nodata": NODATA,
        "compress": "deflate"
    }

    temp_path = output_path.with_suffix(".tmp.tif")

    with rasterio.open(temp_path, "w", **profile) as dst:
        dst.write(arr, 1)

    temp_path.replace(output_path)

    valid = arr[arr != NODATA]

    if valid.size:
        print("Saved:", output_path.name)
        print("Valid cells:", f"{valid.size:,}")
        print("Minimum:", round(float(np.min(valid)), 3))
        print("Maximum:", round(float(np.max(valid)), 3))
    else:
        raise RuntimeError(f"No valid cells in {label}")

    return output_path


# Static environmental predictors
static_sources = {
    "elevation": ROOT / "data/raw/environmental/copernicus_dem_glo30",
    "slope": ROOT / "data/processed/environmental/slope",
    "river_distance": ROOT / "data/processed/environmental/river_distance"
}

for name, folder in static_sources.items():
    files = list(folder.rglob("*.tif")) if folder.exists() else []

    prepare_layer(
        files,
        OUT / f"{name}_srilanka_001deg.tif",
        name
    )

# Monthly CHIRPS rainfall predictors
rain_folder = ROOT / "data/raw/environmental/chirps_rainfall"
rain_files = sorted(rain_folder.glob("chirps_srilanka_*.tif"))

if not rain_files:
    raise FileNotFoundError(
        f"No CHIRPS rainfall rasters found in {rain_folder}"
    )

for rain_file in rain_files:
    prepare_layer(
        [rain_file],
        OUT / f"rainfall_{rain_file.stem.replace('chirps_srilanka_', '')}_001deg.tif",
        f"rainfall {rain_file.stem}"
    )

# Save common grid mask for later training preparation
mask_path = OUT / "sri_lanka_analysis_mask.tif"

with rasterio.open(
    mask_path,
    "w",
    driver="GTiff",
    height=height,
    width=width,
    count=1,
    dtype="uint8",
    crs=TARGET_CRS,
    transform=transform,
    nodata=0,
    compress="deflate"
) as dst:
    dst.write(mask, 1)

print("\n" + "=" * 65)
print("PREDICTOR PREPARATION FINISHED")
print("=" * 65)
print("Output folder:", OUT.resolve())
print("Static predictors: 3")
print("Rainfall rasters prepared:", len(rain_files))
print("Common grid:", width, "x", height)
print("CRS:", TARGET_CRS)
print("Resolution:", RESOLUTION, "degrees")
print("\nNote: CHIRPS values are monthly rainfall totals.")
print("These layers are predictors, not ML predictions.")
