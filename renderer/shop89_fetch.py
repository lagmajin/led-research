"""Fetch CC0 Poly Haven glTF files for the cafe."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests, hashlib, json

HASHES = json.loads(Path(__file__).with_suffix(".json").read_text())
ROOT = Path(__file__).parent / "local-data/shop89"
ASSETS = [
    "outdoor_table_chair_set_01",
    "wine_bottles_01",
    "potted_plant_02",
    "bar_chair_round_01",
]


def get(url):
    r = requests.get(url, headers={"User-Agent": "led-research/1.0"}, timeout=60)
    r.raise_for_status()
    return r


def fetch(name):
    data = get("https://api.polyhaven.com/files/" + name).json()["gltf"]["1k"]["gltf"]
    for key, meta in {"scene.gltf": data, **data["include"]}.items():
        p = (ROOT / name / key).resolve()
        if not p.is_relative_to((ROOT / name).resolve()):
            raise ValueError(p)
        expected = HASHES[p.relative_to(ROOT.resolve()).as_posix()]
        p.parent.mkdir(parents=True, exist_ok=True)
        blob = p.read_bytes() if p.exists() else get(meta["url"]).content
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError(p)
        if not p.exists():
            p.write_bytes(blob)
    print(name, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, ASSETS))
