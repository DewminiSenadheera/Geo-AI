from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.enums import Resampling

source = Path("data/raw/environmental/copernicus_dem_glo30")
output = Path("data/processed/environmental/slope")
output.mkdir(parents=True, exist_ok=True)

tiles = sorted(source.glob("*.tif"))

if not tiles:
    raise FileNotFoundError("No DEM GeoTIFF files found.")

print("DEM tiles:", len(tiles))
print("Starting slope generation...")

for index, src_path in enumerate(tiles, 1):
    dst_path = output / (src_path.stem.replace("_DEM", "_SLOPE") + ".tif")

    if dst_path.exists() and dst_path.stat().st_size > 10000:
        print(f"[{index}/{len(tiles)}] Already exists: {dst_path.name}")
        continue

    print(f"\n[{index}/{len(tiles)}] Processing {src_path.name}")

    with rasterio.open(src_path) as src:
        if src.crs is None:
            raise ValueError(f"Missing CRS: {src_path.name}")

        profile = src.profile.copy()
        profile.update(
            driver="GTiff",
            dtype="float32",
            count=1,
            nodata=-9999.0,
            compress="deflate",
            predictor=3,
            tiled=True,
            blockxsize=512,
            blockysize=512,
            BIGTIFF="IF_SAFER"
        )

        temp_path = dst_path.with_suffix(".tmp.tif")

        with rasterio.open(temp_path, "w", **profile) as dst:
            for row in range(0, src.height, 512):
                for col in range(0, src.width, 512):
                    height = min(512, src.height - row)
                    width = min(512, src.width - col)

                    # One-pixel buffer reduces artificial edge effects.
                    r0 = max(0, row - 1)
                    c0 = max(0, col - 1)
                    r1 = min(src.height, row + height + 1)
                    c1 = min(src.width, col + width + 1)

                    win = Window(c0, r0, c1-c0, r1-r0)
                    data = src.read(1, window=win, masked=True).astype("float32")

                    z = data.filled(np.nan)

                    if np.all(~np.isfinite(z)):
                        result = np.full((height, width), -9999, dtype="float32")
                    else:
                        lat = src.transform.f + (r0 + z.shape[0] / 2) * src.transform.e

                        if src.crs.is_geographic:
                            dx = abs(src.transform.a) * 111320 * np.cos(np.deg2rad(lat))
                            dy = abs(src.transform.e) * 110574
                        else:
                            dx = abs(src.transform.a)
                            dy = abs(src.transform.e)

                        gy, gx = np.gradient(z, dy, dx)
                        slope = np.degrees(np.arctan(np.sqrt(gx**2 + gy**2)))

                        offset_r = row - r0
                        offset_c = col - c0

                        result = slope[
                            offset_r:offset_r + height,
                            offset_c:offset_c + width
                        ].astype("float32")

                        result[~np.isfinite(result)] = -9999

                    dst.write(result, 1, window=Window(col, row, width, height))

        temp_path.replace(dst_path)

    with rasterio.open(dst_path) as check:
        print("  Output:", dst_path.name)
        print("  CRS:", check.crs)
        print("  Dimensions:", check.width, "x", check.height)

print("\n===================================")
print("SLOPE GENERATION COMPLETED")
print("Output folder:", output.resolve())
print("Slope files:", len(list(output.glob("*.tif"))))
print("===================================")
