from pathlib import Path
import requests
import time

out = Path("data/raw/environmental/copernicus_dem_glo30")
out.mkdir(parents=True, exist_ok=True)

bbox = "79.5,5.8,82.0,10.0"
api = (
    "https://hydrological.org/api/v1/datasets/"
    "copernicus-dem-glo30/links.txt"
    f"?bbox={bbox}"
)

print("Requesting Copernicus DEM tile list...")
response = requests.get(api, timeout=60)
response.raise_for_status()

urls = response.text.split()
if not urls:
    raise RuntimeError("No DEM download links were returned.")

print(f"DEM tiles found: {len(urls)}")

session = requests.Session()
downloaded = 0
skipped = 0

for i, url in enumerate(urls, 1):
    name = url.split("?")[0].rsplit("/", 1)[-1]
    if not name:
        name = f"dem_tile_{i}.tif"

    target = out / name

    if target.exists() and target.stat().st_size > 10000:
        print(f"[{i}/{len(urls)}] Already exists: {name}")
        skipped += 1
        continue

    print(f"[{i}/{len(urls)}] Downloading: {name}")

    for attempt in range(3):
        try:
            with session.get(url, stream=True, timeout=(30, 180)) as r:
                r.raise_for_status()
                temp = target.with_suffix(target.suffix + ".part")

                with open(temp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)

            if temp.stat().st_size < 10000:
                temp.unlink(missing_ok=True)
                raise RuntimeError("Downloaded file is unexpectedly small.")

            temp.replace(target)
            downloaded += 1
            break

        except Exception:
            if attempt == 2:
                raise
            time.sleep(3)

print("\nDOWNLOAD FINISHED")
print("New files:", downloaded)
print("Existing files skipped:", skipped)
print("Folder:", out.resolve())
print("Total size (MB):", round(
    sum(p.stat().st_size for p in out.glob("*") if p.is_file()) / 1024**2, 2
))
