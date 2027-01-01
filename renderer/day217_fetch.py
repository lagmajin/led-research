from day140_fetch import root, extract, json, concurrent
import os
from pathlib import Path
import numpy as np

out = (
    Path(__file__).resolve().parents[1]
    / "experiments/radiometry"
    / ("218-transfer" if os.getenv("DL_HOLDOUT") == "218" else "217-feb")
)
days = [5, 12, 14, 18, 19] if out.name == "218-transfer" else [7, 17, 26]


def series(kind):
    return np.genfromtxt(
        next(root.glob(f"Data/Measurements/{kind}/Processed_csv/DL_NL*csv")),
        delimiter=",",
        skip_header=1,
    )


a = series("SkyIrradiance")
times = [
    (int(d), round(t * 60))
    for m, d, t, _, _, b in a
    if m == 2 and d in days and 15.5 <= t <= 16.9 and b > 300
]
need = {(d, t + dt) for d, t in times for dt in (0, 6)}
frames = {}
meters = {}
for k, v in json.loads((root / "index.json").read_text()).items():
    for d in days:
        for desk in [1, 2, 3]:
            if k.endswith(f"/DL_NL_Desk{desk}_Vertical_2002{d:02}.csv"):
                meters[d, desk] = (k, v)
    if "/DL_NL_Sky_2002" in k and k.endswith(".hdr"):
        f = k.split("/")[-1].split("_")
        d = int(f[3][-2:])
        h, m, s = map(int, f[4][:8].split("-"))
        t = round(h * 60 + m + s / 60)
        if (d, t) in need and abs(h * 3600 + m * 60 + s - t * 60) <= 5:
            frames[d, t] = (k, v)
if __name__ == "__main__":
    print(len(times), len(need), need - frames.keys(), len(meters), flush=True)
    assert frames.keys() == need and len(meters) == 3 * len(days)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        list(pool.map(extract, [*meters.values(), *frames.values()]))


def export():
    import csv, zlib

    data = {}
    for (d, j), (k, v) in meters.items():
        with (root / k).open(encoding="utf-8-sig") as file:
            for m, day, h, lux in list(csv.reader(file))[1:]:
                assert int(m) == 2 and int(day) == d
                if (d, round(float(h) * 60)) in need:
                    data[d, round(float(h) * 60), j] = float(lux)
    rows = []
    for d, t in times:
        row = [d, t, *[data[d, t, j] for j in [1, 2, 3]]]
        for dt in (0, 6):
            k, v = frames[d, t + dt]
            assert zlib.crc32((root / k).read_bytes()) == v[3]
            hr, mi, sec = map(int, k.split("/")[-1].split("_")[4][:8].split("-"))
            row.extend(
                [hr * 3600 + mi * 60 + sec - 60 * (t + dt), int("XXX" in k), v[3]]
            )
        rows.append(row)
    np.savetxt(out / "measured.csv", rows, delimiter=",", fmt="%.12g")


if __name__ == "__main__":
    export()
