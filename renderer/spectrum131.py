"""Sipos et al. 2020, Figure 3. Extract plotted knots, never a scan of the chart."""

import hashlib
from urllib.request import urlopen
from pathlib import Path
import numpy as np
import pymupdf

base = Path(__file__).resolve().parent
data = base.parent / "experiments/combustion/131-tea-paths"
pdf = base / "output128/tea131-ref.pdf"
if not pdf.exists():
    pdf.parent.mkdir(exist_ok=True)
    blob = urlopen("https://eoq.hu/evik/evik20-1.pdf", timeout=90).read()
else:
    blob = pdf.read_bytes()
assert (
    hashlib.sha256(blob).hexdigest()
    == "2c934208c62f43a016fa7a14db064032ab742bf19321456ce4d459f7b68df613"
)
if not pdf.exists():
    pdf.write_bytes(blob)
with pymupdf.open(stream=blob, filetype="pdf") as doc:
    g = doc[36].get_drawings()
r = g[239]["rect"]
y0 = r.y0
y100 = g[238]["rect"].y0
curves = []
for x in g[240:260]:
    items = x["items"]
    assert len(items) == 76 and all(a[0] in ("c", "l") for a in items)
    pts = np.array([a[-1] for a in reversed(items)] + [items[0][1]])
    pts = pts[pts[:, 0].argsort()]
    wl = 350 + 400 * (pts[:, 0] - r.x0) / r.width
    assert abs(wl - np.arange(360, 741, 5)).max() < 0.05
    curves.append((y0 - pts[:, 1]) / (y0 - y100))
v = np.array(curves)
quant = np.percentile(v, [10, 50, 90], axis=0)
index = np.argmin(np.mean((v[:, 10:] - quant[1, 10:]) ** 2, axis=1))
print(
    "path in drawing order, rms vs median 410–740",
    index + 1,
    np.sqrt(np.mean((v[index, 10:] - quant[1, 10:]) ** 2)),
)
a = np.c_[np.arange(360, 741, 5), v[index], quant.T]
print(a[::10])
target = pdf.parent / "black131.csv"
np.savetxt(
    target,
    a,
    delimiter=",",
    header=f"wavelength_nm,path_{index + 1},p10,median,p90",
    fmt=["%d"] + ["%.6f"] * 4,
)
if (data / target.name).exists():
    np.testing.assert_array_equal(
        np.loadtxt(data / target.name, delimiter=","), np.loadtxt(target, delimiter=",")
    )
