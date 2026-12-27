"""Freeze the two photometric gains on the three calibration dates."""

from day144 import np, prepare, out
from day141_render import frame
import time, sys


def fit(t):
    sky = t[:, 11]
    X = np.c_[sky, t[:, 8] - sky]
    w = 1 / np.sqrt(np.maximum(t[:, 8], 100))
    return np.linalg.lstsq(w[:, None] * X, w * t[:, 3], rcond=None)[0]


if __name__ == "__main__":
    gain = fit(np.loadtxt(out / "train.csv", delimiter=","))
    print("locked", gain, flush=True)
    sc, update = prepare("full", False)
    for arg in sys.argv[1:]:
        day, h = map(int, arg.split("-"))
        for label, g in [("base", (1, 1)), ("fit", gain)]:
            update(day, h, *g)
            frame(sc, f"{label}_{day}_{h}", out, time.perf_counter())

        if day == 9 and h == 16:
            for label, g in [("sky", (1, 0)), ("solar", (0, 1))]:
                update(day, h, *g)
                frame(sc, f"{label}_{day}_{h}", out, time.perf_counter())
