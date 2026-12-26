import requests, struct, concurrent.futures, json, hashlib, zlib, time
from pathlib import Path

root = Path(__file__).resolve().parent / "local-data/zen92"
root.mkdir(parents=True, exist_ok=True)


def get(lo, hi):
    p = root / f"{lo}-{hi}.bin"
    if p.exists():
        return p.read_bytes()
    for attempt in range(3):
        try:
            r = requests.get(
                "https://zenodo.org/records/5919054/files/Data.zip?download=1",
                headers={"Range": f"bytes={lo}-{hi}"},
                stream=True,
                timeout=210,
            )
            print(r.status_code, r.headers.get("Content-Range"), flush=True)
            if r.status_code != 206 or not r.headers["Content-Range"].startswith(
                f"bytes {lo}-{hi}/"
            ):
                raise ValueError(r.status_code)
            b = r.content
            assert len(b) == hi - lo + 1
            p.write_bytes(b)
            return b
        except Exception as e:
            print(e, flush=True)
            if attempt == 2:
                raise
            time.sleep(5)


def index():
    start = 15942120748
    size = 21025023
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        b = b"".join(
            pool.map(
                lambda offset: get(
                    start + offset, min(start + offset + 4194303, start + size - 1)
                ),
                range(0, size, 4194304),
            )
        )
    p = 0
    records = {}
    while p < len(b):
        assert b[p : p + 4] == b"PK\x01\x02"
        n, m, c = struct.unpack_from("<HHH", b, p + 28)
        name = b[p + 46 : p + 46 + n].decode("utf8", "replace")
        crc, comp, raw = struct.unpack_from("<III", b, p + 16)
        off = struct.unpack_from("<I", b, p + 42)[0]
        extra = b[p + 46 + n : p + 46 + n + m]
        if off == 0xFFFFFFFF:
            while extra:
                tag, count = struct.unpack_from("<HH", extra)
                if tag == 1:
                    off = struct.unpack_from(
                        "<Q",
                        extra,
                        4 + 8 * ((raw == 0xFFFFFFFF) + (comp == 0xFFFFFFFF)),
                    )[0]
                    break
                extra = extra[4 + count :]
        if name.startswith("Data/") and raw:
            records[name] = [off, comp, raw, crc]
        p += 46 + n + m + c
    assert p == size
    (root / "index.json").write_text(json.dumps(records))


def extract(bounds):
    lo, hi = bounds
    data = get(lo, hi)
    for name, (offset, comp, raw, crc) in json.loads(
        (root / "index.json").read_text()
    ).items():
        if not lo <= offset <= hi or "EL_NL_" not in name:
            continue
        p = offset - lo
        assert data[p : p + 4] == b"PK\x03\x04"
        method = struct.unpack_from("<H", data, p + 8)[0]
        n, m = struct.unpack_from("<HH", data, p + 26)
        start = p + 30 + n + m
        if start + comp > len(data):
            continue
        chunk = data[start : start + comp]
        content = zlib.decompress(chunk, -15) if method == 8 else chunk
        assert len(content) == raw and zlib.crc32(content) == crc
        path = (root / name).resolve()
        assert path.is_relative_to(root.resolve())
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(content)


if __name__ == "__main__":
    index()
    doc = root / "ExperimentalProtocol.docx"
    payload = (
        doc.read_bytes()
        if doc.exists()
        else requests.get(
            "https://zenodo.org/records/5919054/files/ExperimentalProtocol.docx?download=1",
            timeout=300,
        ).content
    )
    if (
        hashlib.sha256(payload).hexdigest()
        != "e7f4ebabda83d3d9ca4b92523b60df77c733c2748abe6a07dc4a16c591e5b023"
    ):
        raise ValueError("protocol digest")
    doc.write_bytes(payload)
    ranges = [
        (30003274, 30288411),
        (15885750000, 15885862000),
        (15898630000, 15898910000),
        (6063345664, 6064354700),
        (14513084616, 14513990500),
        (13557, 2493000),
        (27619194, 29130000),
    ]
    with concurrent.futures.ThreadPoolExecutor(7) as pool:
        list(pool.map(extract, ranges))
