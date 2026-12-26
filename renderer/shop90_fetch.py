"""Download only the CC0 assets identified by the experiment manifest."""

import hashlib
import json
from pathlib import Path
import requests

root = Path(__file__).resolve().parent / "local-data"
for key, (url, expected) in json.loads(
    Path(__file__).with_suffix(".json").read_text()
).items():
    p = (root / key).resolve()
    if not p.is_relative_to(root.resolve()) or not url.startswith(
        "https://dl.polyhaven.org/"
    ):
        raise ValueError(key)
    if p.exists():
        data = p.read_bytes()
    else:
        response = requests.get(
            url, headers={"User-Agent": "led-research/1.0"}, timeout=90
        )
        response.raise_for_status()
        data = response.content
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(key)
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("xb") as f:
            f.write(data)
    print(key)
