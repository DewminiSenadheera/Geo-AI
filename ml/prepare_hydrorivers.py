from pathlib import Path
import requests
import zipfile
import geopandas as gpd

base = Path("data/raw/environmental/hydrorivers")
base.mkdir(parents=True, exist_ok=True)

zip_path = base / "HydroRIVERS_Asia.zip"
extract_dir = base / "extracted"
output = Path("data/processed/environmental/hydrorivers")
output.mkdir(parents=True, exist_ok=True)

url = "https://data.hydrosheds.org/file/HydroRIVERS/HydroRIVERS_v10_as_shp.zip"

if not zip_path.exists():
    print("Downloading official HydroRIVERS Asia dataset...")
    with requests.get(url, stream=True, timeout=(30, 300)) as r:
        r.raise_for_status()
        total = 0
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(1024 * 1024):
                if chunk:
                    f.write(chunk)
                    total += len(chunk)
                    print(f"\rDownloaded: {total / 1024**2:.1f} MB", end="")
    print("\nDownload complete.")
else:
    print("Asia river dataset already downloaded.")

print("Extracting dataset...")
extract_dir.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(zip_path) as z:
    z.extractall(extract_dir)

shapefiles = list(extract_dir.rglob("*.shp"))
if not shapefiles:
    raise FileNotFoundError("No shapefile found in HydroRIVERS archive.")

river_file = shapefiles[0]
print("River source:", river_file)

district_file = Path("data/raw/sri_lanka_districts.geojson")
if not district_file.exists():
    raise FileNotFoundError("Sri Lanka district GeoJSON not found.")

print("Reading district boundaries...")
districts = gpd.read_file(district_file)

if districts.crs is None:
    districts = districts.set_crs("EPSG:4326")

districts = districts.to_crs("EPSG:4326")
boundary = districts.geometry.union_all()

print("Reading HydroRIVERS...")
rivers = gpd.read_file(river_file, bbox=boundary.bounds)

if rivers.crs is None:
    raise ValueError("HydroRIVERS source has no CRS.")

rivers = rivers.to_crs("EPSG:4326")
rivers = rivers[rivers.geometry.notna() & ~rivers.geometry.is_empty]

print("Clipping rivers to Sri Lanka...")
rivers = gpd.clip(rivers, boundary)
rivers = rivers[rivers.geometry.notna() & ~rivers.geometry.is_empty]

if rivers.empty:
    raise RuntimeError("No river features intersected Sri Lanka.")

target = output / "sri_lanka_hydrorivers.gpkg"
rivers.to_file(target, driver="GPKG")

print("\n================================")
print("HYDRORIVERS PROCESS COMPLETED")
print("River features:", len(rivers))
print("CRS:", rivers.crs)
print("Output:", target.resolve())
print("================================")
