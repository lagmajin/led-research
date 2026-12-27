"""Transfer experiment 141's frozen calibration to the new date only."""

from day142 import prepare, out, prev, np
from day141_render import frame
import time

gain = 1.4037862189714088
if __name__ == "__main__":
    sc, update = prepare("split")
    rows = []
    for h in range(10, 17):
        update(7, h, gain)
        for i, v in enumerate(prev.meter(sc, spp=262144, seed=142)):
            rows.append([h, i + 1, *v])
    np.savetxt(out / "transfer.csv", rows, delimiter=",", fmt="%.9g", header="CET seat X Y Z")
    sc, update = prepare("split", False)
    for h in (10, 12, 14, 15, 16):
        update(7, h, gain)
        frame(sc, f"transfer_{h}", out, time.perf_counter())
