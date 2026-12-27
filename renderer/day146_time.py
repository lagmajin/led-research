"""Extract synchronized changes. No voltage-to-lux assumptions."""

from day144_fetch import root
from pathlib import Path
import csv, datetime as dt, numpy as np

out = Path(__file__).parent / "output146"
lux = next(root.rglob("*All_200301-200318.csv")).read_text(errors="ignore").splitlines()
assert all("00:06:00" in lux[j] for j in [22, 23])


def key(d, m):
    return f"{d:02}/03/2020 {m // 60:02}:{m % 60:02}"


stamp = {r[:16]: int(r[17:19]) for r in lux if "/03/2020 " in r}
sun = next((root / "Data/Measurements/SkyIrradiance/Raw_csv-txt").glob("DL_NL*"))
ghi = {
    x[:16]: float(x.split(",")[4])
    for x in sun.read_text(encoding="utf-8-sig").splitlines()[1:]
    if "/03/2020 " in x
}
spec = {}
for file in root.rglob("DL_NL_Desk1_*.txt"):
    if "Raw_txt" not in str(file):
        continue
    lines = file.read_text(errors="ignore").splitlines()
    for s in lines:
        if s.startswith("2020-03-"):
            t = dt.datetime.fromisoformat(s.split("\t")[0])
            m = t.hour * 60 + t.minute + t.second / 60 + t.microsecond / 6e7
            spec[key(t.day, round(m / 6) * 6)] = (m - round(m / 6) * 6) * 60
rows = []
for day in [2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17]:
    values = []
    for j in (1, 2, 3):
        f = next(root.rglob(f"DL_NL_Desk{j}_Vertical_2003{day:02}.csv"), None)
        if f:
            with f.open() as fp:
                values.append(
                    {round(float(r[2]) * 60): float(r[3]) for r in csv.reader(list(fp)[1:]) if r[3]}
                )
    if len(values) != 3:
        continue
    for m in range(12 * 60, 17 * 60 + 1, 6):
        k = key(day, m)
        if k not in stamp or any(m not in v for v in values):
            continue
        data = [v[m] for v in values] + [ghi.get(key(day, m + i), np.nan) for i in range(-4, 5)]
        if np.isfinite(data).all() and min(data) > 0:
            rows.append([day, m, stamp[k], spec.get(k, np.nan), *data])
np.savetxt(
    out / "timing.csv",
    rows,
    delimiter=",",
    fmt="%.10g",
    header="day,minute,logger_s,spectrometer_s,E1,E2,E3,GHI[minus4...plus4]",
)
