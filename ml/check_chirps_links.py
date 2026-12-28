import requests

url = "https://hydrological.org/api/v1/datasets/chirps/links"
params = {"bbox": "79.5,5.8,82.0,10.0"}

r = requests.get(url, params=params, timeout=60)
print("HTTP STATUS:", r.status_code)
r.raise_for_status()

data = r.json()
print("\nRESPONSE STRUCTURE:")
print("Top-level keys:", list(data.keys()))

for group in data.get("groups", []):
    print("\nGROUP:", group.get("name", ""))
    for item in group.get("links", [])[:5]:
        print(item)
