"""Verify and fetch the additional public inputs, without replacing existing data."""

from pathlib import Path
import requests, hashlib

root = Path(__file__).resolve().parent / "local-data"
for key, url, expected in [
    (
        "outdoor87/brick91.png",
        "https://dl.polyhaven.org/file/ph-assets/Textures/png/2k/brick_wall_02/brick_wall_02_disp_2k.png",
        "e14a37a7acc83e29ae1a9fb8d63841ba13b4fd2cf2757bb11393c9cdfb330449",
    ),
    (
        "CIE_std_illum_A_1nm.csv",
        "https://files.cie.co.at/Publications-datasets/CIE_std_illum_A_1nm.csv",
        "61ef23fe146b8b665c74706717ab28cec7db6c9022993490bdc71991f43cb59b",
    ),
]:
    path = root / key
    if path.exists():
        data = path.read_bytes()
    else:
        r = requests.get(url, headers={"User-Agent": "led-research/1.0"}, timeout=90)
        r.raise_for_status()
        data = r.content
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(key)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(data)
    print(key, expected)
