from pathlib import Path
import json
import rasterio
import numpy as np
from rasterio.features import geometry_mask, geometry_window

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
DISTRICT_PATH = RAW / "sri_lanka_districts.geojson"
RASTER_FILES = {
    "Flood": RAW / "unesco_ditwah" / "flood_raster.tif",
    "Landslide": RAW / "unesco_ditwah" / "landslide_raster.tif",
}

def count_all_mapped_pixels(src):
    """Count valid value-1 pixels in blocks to avoid loading the whole raster."""
    total = 0
    for _, window in src.block_windows(1):
        block = src.read(1, window=window, masked=True)
        valid = ~np.ma.getmaskarray(block)
        total += int(np.count_nonzero(valid & (np.asarray(block.data) == 1)))
    return total

def count_inside_district(src, geometry):
    """Same pixel-centre rule used by the GeoAI app."""
    try:
        window = geometry_window(src, [geometry])
        data = src.read(1, window=window, masked=True)
        inside = geometry_mask(
            [geometry],
            out_shape=data.shape,
            transform=src.window_transform(window),
            invert=True,
            all_touched=False,
        )
        valid = ~np.ma.getmaskarray(data)
        mapped = valid & inside & (np.asarray(data.data) == 1)
        return int(np.count_nonzero(mapped))
    except Exception:
        return 0

def main():
    print("=" * 68)
    print("GeoAI Sri Lanka - District Analysis Validation")
    print("=" * 68)

    if not DISTRICT_PATH.exists():
        raise FileNotFoundError(
            f"Missing district file: {DISTRICT_PATH}\n"
            "Expected: data/raw/sri_lanka_districts.geojson"
        )

    with DISTRICT_PATH.open("r", encoding="utf-8") as f:
        geojson = json.load(f)

    features = geojson.get("features", [])
    names = [
        feature.get("properties", {}).get("district_name")
        for feature in features
    ]
    valid_names = [name for name in names if name]
    unique_names = set(valid_names)

    print(f"District features: {len(features)}")
    print(f"Named districts: {len(valid_names)}")
    print(f"Unique district names: {len(unique_names)}")
    print(f"Duplicate names: {len(valid_names) - len(unique_names)}")

    if len(features) != 25 or len(unique_names) != 25:
        print("WARNING: Expected 25 unique Sri Lankan district polygons.")
    else:
        print("PASS: 25 unique district polygons found.")

    for label, raster_path in RASTER_FILES.items():
        print("\n" + "-" * 68)
        print(f"{label}: {raster_path.name}")

        if not raster_path.exists():
            print("ERROR: Raster file not found.")
            continue

        with rasterio.open(raster_path) as src:
            print(f"Raster CRS: {src.crs}")
            print(f"Raster dimensions: {src.width:,} x {src.height:,}")
            print(f"NoData value: {src.nodata}")
            print(f"Raster bounds: {src.bounds}")

            if src.crs is None or src.crs.to_epsg() != 4326:
                print("ERROR: This validation expects raster CRS EPSG:4326.")
                continue

            total = count_all_mapped_pixels(src)
            district_counts = {}

            for feature in features:
                name = feature.get("properties", {}).get(
                    "district_name", "Unknown"
                )
                geometry = feature.get("geometry")
                if geometry:
                    district_counts[name] = count_inside_district(src, geometry)
                else:
                    district_counts[name] = 0

            district_sum = sum(district_counts.values())
            difference = total - district_sum

            print(f"All-raster valid value-1 pixels: {total:,}")
            print(f"Sum of district mapped pixels: {district_sum:,}")
            print(f"Raster pixels not counted in district sum: {difference:,}")

            if district_sum <= total:
                print("PASS: District sum does not exceed the raster-wide total.")
            else:
                print("WARNING: District sum exceeds raster-wide total.")
                print("Check for overlapping district polygons or duplicate geometries.")

            print("\nTop 5 districts:")
            for name, count in sorted(
                district_counts.items(), key=lambda item: item[1], reverse=True
            )[:5]:
                print(f"  {name:<20} {count:>15,}")

            print(
                "\nNote: The difference is not automatically an error. "
                "It can include mapped pixels outside Sri Lanka's district "
                "polygons or pixels whose centres are not inside a polygon. "
                "NoData is not treated as safe."
            )

    print("\n" + "=" * 68)
    print("Validation run complete.")
    print("Send the complete terminal output for interpretation.")
    print("=" * 68)

if __name__ == "__main__":
    main()
