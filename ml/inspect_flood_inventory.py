from pathlib import Path
import geopandas as gpd
import pandas as pd

ROOT = Path(".")
FOLDER = ROOT / "data/processed/world_bank_flood_clean"

files = sorted(FOLDER.rglob("*.gpkg"))

print("=" * 75)
print("GEOAI - FLOOD TRAINING DATA INVENTORY")
print("=" * 75)
print("GeoPackages found:", len(files))

if not files:
    raise FileNotFoundError(f"No GeoPackages found in {FOLDER}")

summary = []

for path in files:
    try:
        gdf = gpd.read_file(path)

        if "class_name" in gdf.columns:
            counts = (
                gdf["class_name"]
                .fillna("MISSING")
                .astype(str)
                .value_counts()
            )
            classes = " | ".join(
                f"{name}: {count}" for name, count in counts.items()
            )
        else:
            classes = "NO class_name FIELD"

        summary.append({
            "file": path.name,
            "features": len(gdf),
            "crs": str(gdf.crs),
            "classes": classes
        })

        print(f"\n{path.name}")
        print("Features:", len(gdf))
        print("CRS:", gdf.crs)
        print("Classes:", classes)

    except Exception as exc:
        print(f"\nERROR: {path.name}")
        print(str(exc))

if summary:
    output = ROOT / "data/processed/ml_training"
    output.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(summary).to_csv(
        output / "flood_inventory_summary.csv",
        index=False
    )

    print("\n" + "=" * 75)
    print("INVENTORY COMPLETED")
    print("Summary saved to:", output / "flood_inventory_summary.csv")
    print("=" * 75)
