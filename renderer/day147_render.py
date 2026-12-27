import day146_render as r
from day147_fetch import path
from day147_fit import solve
import numpy as np

if __name__ == "__main__":
    r.out = path
    width = float(np.median(solve()[2]))
    sc, u = r.prepare(width - 120)
    for day, h in [(17, 15.8), (9, 16), (13, 15.9), (11, 16)]:
        r.render(sc, u, day, h, "photo")
