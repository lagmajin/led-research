"""Private research cache only. SKYSPECTRA, Priji Balakrishnan, CC BY-NC-ND 4.0."""

from pathlib import Path
import urllib.request

url = "https://zenodo.org/records/8147546/files/spectral_patch_radiance.csv"
for suffix, start, end in [("", 0, 2000000), ("f", 1222500000, 1228500000)]:
    dst = Path(__file__).with_name(f"patch143{suffix}.tmp")
    if dst.exists() and dst.stat().st_size == end - start + 1:
        continue
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status != 206 or not r.headers["Content-Range"].startswith(f"bytes {start}-{end}/"):
            raise RuntimeError("Range request failed")
        data = r.read()
        assert len(data) == end - start + 1
        dst.write_bytes(data)
