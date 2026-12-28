from pathlib import Path
import pandas as pd
import geopandas as gpd

# Project paths
project = Path.cwd()
csv_path = project / "data/processed/validation/all_files_spatial_outliers.csv"
data_root = project / "data/processed/world_bank_flood_clean"
district_path = project / "data/raw/sri_lanka_districts.geojson"

output_path = project / "data/processed/validation/spatial_outliers_diagnostic.csv"

# Read flagged features
audit = pd.read_csv(csv_path)
districts = gpd.read_file(district_path).to_crs("EPSG:5235")
district_union = districts.geometry.union_all()

results = []

# Process each source file only once
for source_path, group in audit.groupby("source_path"):
    file_path = data_root / source_path

    if not file_path.exists():
        print(f"FILE NOT FOUND: {file_path}")
        continue

    print(f"Checking: {source_path}")

    gdf = gpd.read_file(file_path)

    if gdf.crs is None:
        print("  SKIPPED: Source CRS is missing")
        continue

    gdf = gdf.to_crs("EPSG:5235")

    for _, row in group.iterrows():
        index = int(row["feature_index"])

        if index < 0 or index >= len(gdf):
            results.append({
                "source_path": source_path,
                "feature_index": index,
                "class_name": row["class_name"],
                "status": row["status"],
                "diagnostic": "INDEX_NOT_FOUND"
            })
            continue

        geom = gdf.geometry.iloc[index]

        if geom is None or geom.is_empty:
            results.append({
                "source_path": source_path,
                "feature_index": index,
                "class_name": row["class_name"],
                "status": row["status"],
                "diagnostic": "EMPTY_GEOMETRY"
            })
            continue

        valid = geom.is_valid
        representative_point = geom.representative_point()
        point_inside = district_union.covers(representative_point)

        if row["status"] == "NO_INTERSECTION":
            distance_km = geom.distance(district_union) / 1000
        else:
            distance_km = representative_point.distance(district_union) / 1000

        if not valid:
            diagnostic = "INVALID_GEOMETRY"
        elif row["status"] == "PARTIAL_OUTSIDE" and point_inside:
            diagnostic = "PARTIAL_CROSSING_POINT_INSIDE"
        elif row["status"] == "PARTIAL_OUTSIDE":
            diagnostic = "PARTIAL_CROSSING_POINT_OUTSIDE"
        elif distance_km <= 1:
            diagnostic = "NO_INTERSECTION_NEAR_DISTRICT"
        else:
            diagnostic = "NO_INTERSECTION_FAR_FROM_DISTRICT"

        results.append({
            "source_path": source_path,
            "feature_index": index,
            "class_name": row["class_name"],
            "status": row["status"],
            "geometry_valid": valid,
            "geometry_type": geom.geom_type,
            "area_km2": geom.area / 1_000_000,
            "representative_point_inside_district": point_inside,
            "distance_to_district_km": round(distance_km, 4),
            "diagnostic": diagnostic
        })

# Save diagnostic report
result_df = pd.DataFrame(results)
result_df.to_csv(output_path, index=False)

print("\n========== AUDIT SUMMARY ==========")
print("Features checked:", len(result_df))

if not result_df.empty:
    print("\nDiagnostic counts:")
    print(result_df["diagnostic"].value_counts().to_string())

    print("\nClass and diagnostic breakdown:")
    print(pd.crosstab(
        result_df["class_name"],
        result_df["diagnostic"]
    ).to_string())

print("\nReport saved to:")
print(output_path)
