"""Digitize only the 31 reported red data markers in Donner et al., Fig. 3 left.
The source PDF is read locally. No scan, photograph or original plot is copied.
"""

import hashlib, argparse
from pathlib import Path
import numpy as np
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
URL = "https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Donner09.pdf"
HASH = "0fe637fc86c00be41e4fb2e15957d215ebdd6592bc2550e1eaced5330d396733"


def digitize(file):
    import pymupdf

    if not file.exists():
        with urlopen(Request(URL, headers={"User-Agent": "led-research/1.0"}), timeout=90) as f:
            content = f.read()
        assert hashlib.sha256(content).hexdigest() == HASH
        file.parent.mkdir(exist_ok=True)
        with file.open("xb") as f:
            f.write(content)
    blob = file.read_bytes()
    if hashlib.sha256(blob).hexdigest() != HASH:
        raise ValueError("PDF checksum changed. Inspect Figure 3 and tick positions before extracting.")
    with pymupdf.open(stream=blob, filetype="pdf") as doc:
        lines = doc[3].get_drawings()
    # Calibrate from the two horizontal gridlines marked 0 and 1.
    grids = [
        item["rect"]
        for item in lines
        if item["rect"].x0 < 90
        and item["rect"].x1 < 300
        and item["rect"].width > 199
        and item["rect"].height < 0.01
        and item["rect"].y0 < 190
        and item["color"]
        and 0.70 < item["color"][0] < 0.79
    ]
    grids.sort(key=lambda r: -r.y0)
    assert len(grids) == 5
    ymax, ymin = grids[0].y0, grids[-1].y0
    x0, x1 = grids[0].x0, grids[0].x1
    assert (
        np.max(abs((ymax - np.array([r.y0 for r in grids])) / (ymax - ymin) - np.arange(5) * 0.25))
        < 0.0004
    )
    # Ignore the legend and all curves except the red series.
    series = [
        item
        for item in lines
        if item["color"] == (1.0, 0.0, 0.0) and item["rect"].x1 < 300 and len(item["items"]) == 31
    ]
    assert len(series) == 1
    items = [e for e in series[0]["items"] if e[0] == "l" and e[1].y >= ymin - 0.01]
    coords = np.array([list(items[0][1])] + [list(e[2]) for e in items])
    x, y = coords.T
    angle = (x - x0) / (x1 - x0) * 180 - 90
    degrees = np.arange(-75, 76, 5)
    assert np.max(abs(angle - degrees)) < 0.035
    response = (ymax - y) / (ymax - ymin)
    assert np.all((response > 0) & (response <= 1.001))
    print("red points", len(x), "max degree drift", np.max(abs(angle - degrees)))
    return np.column_stack((degrees, response))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pdf", type=Path, default=ROOT / "output128/Donner09.pdf")
    args = p.parse_args()
    data = digitize(args.pdf)
    path = ROOT / "output128/wax-response.csv"
    path.parent.mkdir(exist_ok=True)
    np.savetxt(
        path, data, fmt=["%d", "%.5f"], delimiter=",", header="angle_deg,normalized_response_fig3_left"
    )
    expected = ROOT.parent / "experiments/combustion/128-candle-study/wax-response.csv"
    if expected.exists():
        np.testing.assert_array_equal(
            np.loadtxt(path, delimiter=","), np.loadtxt(expected, delimiter=",")
        )
    print(path)
