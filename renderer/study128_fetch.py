"""Download CC0 assets without overwriting mismatched files. Run from repo root."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import requests
from requests.adapters import HTTPAdapter

root = Path(__file__).resolve().parent
base = root / "local-data/study128"
manifest = Path(__file__).with_suffix(".json")
assets = {
    "brass_candleholders": "2k",
    "tea_set_01": "2k",
    "book_encyclopedia_set_01": "2k",
    "vintage_pocket_watch": "2k",
    "ceramic_vase_02": "1k",
    "wood_table_001": "2k",
    "clay_plaster": "2k",
    "rough_linen": "2k",
    "wood_table_worn": "2k",
    "american_walnut_veneer": "2k",
}


def read(url):
    if not url.startswith(("https://api.polyhaven.com/", "https://dl.polyhaven.org/")):
        raise ValueError(url)
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=3))
        r = session.get(
            url,
            headers={"User-Agent": "led-research/1.0 (https://github.com/lagmajin/led-research)"},
            timeout=90,
        )
        r.raise_for_status()
        return r.content


def get(name):
    if manifest.exists():
        saved = json.loads(manifest.read_bytes())[name]
        files = [(base / name / f, h) for f, h in saved.items()]
        if all(p.is_file() for p, h in files):
            for p, h in files:
                if hashlib.sha256(p.read_bytes()).hexdigest() != h:
                    raise ValueError(p)
            print(name, len(files), "in cache", flush=True)
            return name, saved
    data = json.loads(read("https://api.polyhaven.com/files/" + name))
    gltf = data["gltf"][assets[name]]["gltf"]
    checked = {}
    for key, meta in {"scene.gltf": gltf, **gltf["include"]}.items():
        pa = (base / name / key).resolve()
        if not pa.is_relative_to((base / name).resolve()):
            raise ValueError(key)
        b = pa.read_bytes() if pa.exists() else read(meta["url"])
        if hashlib.md5(b).hexdigest() != meta["md5"]:
            raise ValueError(pa)
        digest = hashlib.sha256(b).hexdigest()
        if manifest.exists() and digest != json.loads(manifest.read_bytes())[name][key]:
            raise ValueError((name, key))
        if not pa.exists():
            pa.parent.mkdir(parents=True, exist_ok=True)
            pa.write_bytes(b)
        checked[key] = digest
    print(name, len(checked), flush=True)
    return name, checked


def pastry():
    entries = json.loads((root / "shop90_fetch.json").read_bytes())
    keys = [k for k in entries if k.startswith("shop90/croissant/")]
    if not keys:
        raise ValueError("Missing croissant manifest")
    for key in keys:
        url, expected = entries[key]
        p = (root / "local-data" / key).resolve()
        if not p.is_relative_to((root / "local-data/shop90/croissant").resolve()):
            raise ValueError(key)
        data = p.read_bytes() if p.exists() else read(url)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(key)
        if not p.exists():
            p.parent.mkdir(exist_ok=True, parents=True)
            with p.open("xb") as f:
                f.write(data)
    print("croissant", len(keys), flush=True)


if __name__ == "__main__":
    pastry()
    with ThreadPoolExecutor(4) as pool:
        files = dict(pool.map(get, assets))
    if not manifest.exists():
        manifest.write_text(json.dumps(files, sort_keys=True, indent=2) + "\n")
