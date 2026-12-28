from pathlib import Path
import requests
import gzip
import shutil
import rasterio
from rasterio.windows import from_bounds
from rasterio.errors import WindowError

# Historical flood-event months identified from project data
MONTHS = [
    "2003.04", "2003.05",
    "2007.11", "2007.12",
    "2008.10", "2008.11", "2008.12",
    "2010.04", "2010.05",
    "2014.10", "2014.11", "2014.12"
]

BASES = [
    "https://data.chc.ucsb.edu/products/CHIRPS/v2.0/global_monthly/tifs/",
    "https://data.chc.ucsb.edu/products/CHIRPS-2.0/global_monthly/tifs/",
]

OUT = Path("data/raw/environmental/chirps_rainfall")
OUT.mkdir(parents=True, exist_ok=True)

# Sri Lanka approximate bounding box
BOUNDS = (79.5, 5.8, 82.0, 10.0)

session = requests.Session()
session.headers.update({"User-Agent": "GeoAI-Sri-Lanka/1.0"})

def download_file(month):
    filename = f"chirps-v2.0.{month}.tif.gz"
    tif_name = filename[:-3]
    final_path = OUT / f"chirps_srilanka_{month.replace('.', '_')}.tif"

    if final_path.exists() and final_path.stat().st_size > 1000:
        print("Already exists:", final_path.name)
        return True

    for base in BASES:
        url = base + filename
        try:
            print(f"\nChecking: {url}")
            response = session.get(url, stream=True, timeout=90)

            if response.status_code != 200:
                print("Not available here:", response.status_code)
                response.close()
                continue

            gz_path = OUT / filename
            tif_path = OUT / tif_name

            with open(gz_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
            response.close()

            if gz_path.stat().st_size < 1000:
                raise RuntimeError("Downloaded file is unexpectedly small.")

            print("Downloaded:", round(gz_path.stat().st_size / 1e6, 2), "MB")

            with gzip.open(gz_path, "rb") as src, open(tif_path, "wb") as dst:
                shutil.copyfileobj(src, dst)

            with rasterio.open(tif_path) as src:
                window = from_bounds(*BOUNDS, transform=src.transform)
                window = window.round_offsets().round_lengths()
                window = window.intersection(
                    rasterio.windows.Window(0, 0, src.width, src.height)
                )

                if window.width <= 0 or window.height <= 0:
                    raise RuntimeError("Sri Lanka area is outside raster.")

                data = src.read(window=window)
                transform = src.window_transform(window)

                profile = src.profile.copy()
                profile.update(
                    height=data.shape[1],
                    width=data.shape[2],
                    transform=transform,
                    compress="deflate"
                )

                with rasterio.open(final_path, "w", **profile) as dst:
                    dst.write(data)

            gz_path.unlink(missing_ok=True)
            tif_path.unlink(missing_ok=True)

            print("SUCCESS:", final_path)
            print("Raster size:", data.shape)
            print("CRS:", profile.get("crs"))
            return True

        except Exception as e:
            print("This URL failed:", str(e))
            for p in [OUT / filename, OUT / tif_name]:
                p.unlink(missing_ok=True)

    print("FAILED:", month)
    return False


print("=" * 60)
print("GEOAI - CHIRPS RAINFALL DOWNLOAD")
print("=" * 60)

success = []
failed = []

for month in MONTHS:
    if download_file(month):
        success.append(month)
    else:
        failed.append(month)

print("\n" + "=" * 60)
print("DOWNLOAD SUMMARY")
print("=" * 60)
print("Successful:", len(success), "/", len(MONTHS))
print("Failed:", len(failed))
print("Output folder:", OUT)

if failed:
    print("Months not downloaded:", ", ".join(failed))
else:
    print("All requested monthly rainfall files downloaded.")
