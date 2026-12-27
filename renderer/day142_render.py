from day142 import prepare, out
from day141_render import frame
import time

if __name__ == "__main__":
    for mode in ["perez", "split"]:
        sc, update = prepare(mode, False)
        for h in (15, 10, 12, 14, 16):
            update(7, h)
            frame(sc, f"{mode}_{h}", out, time.perf_counter())
