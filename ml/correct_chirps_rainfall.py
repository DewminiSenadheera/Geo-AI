from pathlib import Path
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin

ROOT = Path(".")
DISTRICT_FILE = ROOT / "data/raw/sri_lanka_districts.geojson"
RAIN_DIR = ROOT / "data/raw/environmental/chirps_rainfall"
OUT = ROOT / "data/processed/environmental/ml_predictors"

RES = 0.01
NODATA = -9999.0
CRS = "EPSG:4326"

OUT.mkdir(parents=True, exist_ok=True)

gdf = gpd.read_file(DISTRICT_FILE)
if gdf.crs is None:
    gdf = gdf.set_crs(CRS)
gdf = gdf.to_crs(CRS)

west, south, east, north = gdf.total_bounds
width = int(np.ceil((east - west) / RES))
height = int(np.ceil((north - south) / RES))
transform = from_origin(west, north, RES, RES)

mask = rasterize(
    [(geom, 1) for geom in gdf.geometry],
    out_shape=(height, width),
    transform=transform,
    fill=0,
    dtype="uint8"
)

files = sorted(RAIN_DIR.glob("chirps_srilanka_*.tif"))

if len(files) != 12:
    raise RuntimeError(f"Expected 12 rainfall files, found {len(files)}")

print("=" * 60)
print("GEOAI - CHIRPS RAINFALL CORRECTION")
print("=" * 60)

for path in files:
    output = OUT / f"rainfall_{path.stem.replace('chirps_srilanka_', '')}_001deg.tif"

    with rasterio.open(path) as src:
        original = src.read(1).astype("float32")

        print("\nSource:", path.name)
        print("Source NoData:", src.nodata)
        print("Source dimensions:", src.width, "x", src.height)

        # Negative values are invalid for precipitation.
        invalid = ~np.isfinite(original) | (original < 0)

        if src.nodata is not None:
            invalid |= np.isclose(original, src.nodata)

        clean = original.copy()
        clean[invalid] = NODATA

        valid_source = clean[clean != NODATA]

        if valid_source.size == 0:
            raise RuntimeError(f"No valid rainfall values in {path.name}")

        destination = np.full(
            (height, width), NODATA, dtype="float32"
        )

        reproject(
            source=clean,
            destination=destination,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=NODATA,
            dst_transform=transform,
            dst_crs=CRS,
            dst_nodata=NODATA,
            resampling=Resampling.bilinear
        )

    destination[mask == 0] = NODATA
    destination[~np.isfinite(destination)] = NODATA
    destination[destination < 0] = NODATA

    valid = destination[destination != NODATA]

    if valid.size == 0:
        raise RuntimeError(f"No valid output cells: {path.name}")

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "float32",
        "crs": CRS,
        "transform": transform,
        "nodata": NODATA,
        "compress": "deflate"
    }

    temp = output.with_name(output.stem + ".tmp.tif")

    with rasterio.open(temp, "w", **profile) as dst:
        dst.write(destination, 1)

    temp.replace(output)

    print("Corrected:", output.name)
    print("Valid cells:", f"{valid.size:,}")
    print("Rainfall minimum:", round(float(valid.min()), 2), "mm")
    print("Rainfall maximum:", round(float(valid.max()), 2), "mm")

print("\n" + "=" * 60)
print("RAINFALL CORRECTION COMPLETED")
print("Files corrected:", len(files))
print("Output:", OUT.resolve())
print("Negative rainfall values excluded as invalid.")
print("=" * 60)
