"""Extract only matching public Pierson records. Reuse experiment 92 ZIP index."""

import json, struct, zlib, concurrent.futures
from zen92 import root, index, get


def extract(item):
    name, (off, size, raw, crc) = item
    dest = root / name
    if dest.exists() and zlib.crc32(dest.read_bytes()) == crc:
        return
    for chunk in root.glob("*-*.bin"):
        lo, hi = map(int, chunk.stem.split("-"))
        if lo <= off and off + size + 300 < hi:
            buf = chunk.read_bytes()[off - lo :]
            break
    else:
        buf = get(off, off + size + 400)
    a, b = struct.unpack_from("<HH", buf, 26)
    payload = buf[30 + a + b : 30 + a + b + size]
    data = zlib.decompress(payload, -15) if buf[8] == 8 else payload
    assert len(data) == raw and zlib.crc32(data) == crc and dest.resolve().is_relative_to(root.resolve())
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(name, flush=True)


if __name__ == "__main__":
    if not (root / "index.json").exists():
        index()
    records = json.loads((root / "index.json").read_text())
    items = [
        (k, v)
        for k, v in records.items()
        if "DL_NL_" in k
        and (
            k.endswith(("_Glazing.usr", "_Lark.3dm", "_Lark.txt"))
            or "SkyIrradiance/Processed_csv" in k
            or ("Measurements" in k and "Processed_csv" in k and k.endswith("_200305.csv"))
        )
    ]
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(extract, items))
