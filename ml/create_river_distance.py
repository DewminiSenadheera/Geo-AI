from pathlib import Path
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt
from rasterio.windows import Window

dem_dir = Path("data/raw/environmental/copernicus_dem_glo30")
river_file = Path("data/processed/environmental/hydrorivers/sri_lanka_hydrorivers.gpkg")
out_dir = Path("data/processed/environmental/river_distance")
out_dir.mkdir(parents=True, exist_ok=True)

if not river_file.exists():
    raise FileNotFoundError(river_file)

print("Reading Sri Lanka river network...")
rivers = gpd.read_file(river_file)

if rivers.crs is None:
    raise ValueError("River dataset CRS is missing.")

rivers = rivers.to_crs("EPSG:4326")
rivers = rivers[rivers.geometry.notna() & ~rivers.geometry.is_empty]

tiles = sorted(dem_dir.glob("*.tif"))
if not tiles:
    raise FileNotFoundError("No DEM tiles found.")

print("River features:", len(rivers))
print("DEM tiles:", len(tiles))

for index, dem_path in enumerate(tiles, 1):
    output_path = out_dir / (dem_path.stem.replace("_DEM", "_RIVER_DISTANCE") + ".tif")

    if output_path.exists() and output_path.stat().st_size > 10000:
        print(f"[{index}/{len(tiles)}] Already exists:", output_path.name)
        continue

    print(f"\n[{index}/{len(tiles)}] Processing:", dem_path.name)

    with rasterio.open(dem_path) as src:
        if src.crs is None or not src.crs.is_geographic:
            raise ValueError("Expected geographic DEM in EPSG:4326.")

        bounds = src.bounds
        tile_rivers = rivers.cx[bounds.left:bounds.right, bounds.bottom:bounds.top]
        shapes = [
            (geom, 1)
            for geom in tile_rivers.geometry
            if geom is not None and not geom.is_empty
        ]

        if not shapes:
            print("No river features in this tile; skipping.")
            continue

        river_mask = rasterize(
            shapes,
            out_shape=(src.height, src.width),
            transform=src.transform,
            fill=0,
            dtype="uint8",
            all_touched=True
        ).astype(bool)

        if not river_mask.any():
            print("No river pixels burned into this tile; skipping.")
            continue

        latitude = (bounds.top + bounds.bottom) / 2
        pixel_width_m = abs(src.transform.a) * 111320 * np.cos(np.deg2rad(latitude))
        pixel_height_m = abs(src.transform.e) * 110574

        print("Calculating distance in metres...")
        distance = distance_transform_edt(
            ~river_mask,
            sampling=(pixel_height_m, pixel_width_m)
        ).astype("float32")

        dem_valid = src.dataset_mask() > 0
        distance[~dem_valid] = -9999.0

        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            count=1,
            dtype="float32",
            nodata=-9999.0,
            compress="deflate",
            predictor=3,
            tiled=True,
            blockxsize=512,
            blockysize=512,
            BIGTIFF="IF_SAFER"
        )

        temp_path = output_path.with_suffix(".tmp.tif")
        with rasterio.open(temp_path, "w", **profile) as dst:
            dst.write(distance, 1)

        temp_path.replace(output_path)

        valid = distance[dem_valid]
        if valid.size:
            print("Minimum distance (m):", round(float(valid.min()), 2))
            print("Maximum distance (m):", round(float(valid.max()), 2))

    print("Saved:", output_path.name)

print("\n================================")
print("RIVER DISTANCE GENERATION FINISHED")
print("Output folder:", out_dir.resolve())
print("Generated rasters:", len(list(out_dir.glob("*.tif"))))
print("================================")
print("Note: Distances use local pixel-size approximation.")
print("Tile-edge and national-boundary effects must be considered.")
