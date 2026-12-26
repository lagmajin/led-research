import cupy as cp
from model98 import *
import json

kernel = cp.RawKernel((root / "shell98.cu").read_text(), "slab")


def simulate(q, seed, n):
    y = cp.zeros((len(q), n // 256, 2), "f")
    kernel((n // 256, len(q)), (256,), (cp.asarray(q, dtype="f"), y, np.uint32(seed)))
    return y.sum(1).get() / n


if __name__ == "__main__":
    wl = np.arange(380, 781, 20)
    # Shimadzu UV Talk Letter 11, Fig 11, graph digitization.
    measured = np.array(
        [
            0.325,
            0.351,
            0.356,
            0.360,
            0.367,
            0.372,
            0.376,
            0.380,
            0.384,
            0.388,
            0.392,
            0.395,
            0.398,
            0.400,
            0.404,
            0.408,
            0.412,
            0.415,
            0.418,
            0.422,
            0.426,
        ]
    )
    s = 2.8 * (wl / 550) ** (-0.45)
    grid = np.linspace(0.001, 0.034, 16)
    q = np.array([[2.6, v, k] for v in s[::2] for k in grid])
    table = simulate(q, 108, 131072)[:, 0].reshape(-1, len(grid))
    assert (np.diff(table) < 0).all()
    a = [np.interp(y, row[::-1], grid[::-1]) for y, row in zip(measured[::2], table)]
    q = np.stack([np.full(len(s), 2.6), s, np.interp(wl, wl[::2], a)], 1)
    pred = simulate(q, 334, 524288)
    np.savetxt(
        root / "slab98.csv",
        np.column_stack([wl, measured, q, pred]),
        delimiter=",",
        header="nm,total_measured,mm,scatter_per_mm,absorb_per_mm,prediction,ballistic",
        fmt="%.10g",
    )
    print(
        "holdout",
        np.sqrt(np.mean((measured - pred[:, 0])[1::2] ** 2)),
        q.min(0),
        q.max(0),
    )
