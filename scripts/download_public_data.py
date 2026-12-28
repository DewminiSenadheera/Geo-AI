from pathlib import Path
import requests
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TIMEOUT = 90

URLS = {
    "unesco_ditwah": {
        "flood_raster": "https://ihp-wins.unesco.org/dataset/272b43ab-f629-4996-b85a-c4cb6a70f136/resource/d31763d6-63c7-4f9d-a2fd-79f78e370844/download/srilanka_flood_4326_cog.tif",
        "landslide_raster": "https://ihp-wins.unesco.org/dataset/272b43ab-f629-4996-b85a-c4cb6a70f136/resource/acf55a75-ebf6-43f2-9600-962b55f08847/download/srilanka_landslide_4326_cog.tif",
        "vector_zip": "https://ihp-wins.unesco.org/dataset/272b43ab-f629-4996-b85a-c4cb6a70f136/resource/765e5288-462c-43b3-90e6-b94a86dc62dd/download/srilanka-november-2025.zip",
    },
    "world_bank_flood": {
        "historical_flood_may_2007.zip": "https://datacatalogfiles.worldbank.org/ddh-published/0038275/1/DR0046695/a6_vaessa_hfm_2007.zip",
        # Additional event files are listed on the World Bank dataset page; download selectively there.
    }
}

def download(url: str, target: Path):
    if target.exists() and target.stat().st_size > 0:
        print(f"[SKIP] already exists: {target.name}")
        return True
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"[GET] {target.name}")
    tmp = target.with_suffix(target.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=TIMEOUT, headers={"User-Agent": "GeoAI-SriLanka-Student-Project/1.0"}) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            got = 0
            with tmp.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        got += len(chunk)
                        if total:
                            print(f"\r  {got/total:.1%}", end="")
        tmp.replace(target)
        print(f"\n[OK] {target} ({target.stat().st_size/1024/1024:.1f} MB)")
        return True
    except Exception as e:
        print(f"\n[ERROR] {target.name}: {e}")
        if tmp.exists():
            tmp.unlink()
        return False

def main():
    ok, failed = 0, 0
    for group, items in URLS.items():
        folder = RAW / group
        for name, url in items.items():
            suffix = Path(url.split("?")[0]).suffix or ".dat"
            target = folder / (name if Path(name).suffix else name + suffix)
            if download(url, target):
                ok += 1
            else:
                failed += 1
    print(f"\nFinished. Successful: {ok}; failed: {failed}")
    print("If a source blocks automated downloads, open data/DATA_SOURCES.md and download from its official page.")
    if failed:
        sys.exit(1)

if __name__ == "__main__":
    main()
