"""Independent calibration and held-out decomposition. Keep paired vetoes within a block."""

from events132 import Gate, mi, dr, base, folder
from pack133 import setup, sample
import numpy as np
from types import SimpleNamespace


def run():
    base.flame.register(model="zoned", ch_scale=0.022, bent=True)
    mi.register_bsdf("gate132", lambda p: Gate(p))
    for k, seed in [("C", 137000), ("T", 138000)]:
        plan = SimpleNamespace(prepare=lambda i: i)
        s, a = setup(k, plan, gate=True)
        a.seed = seed
        a.spp = 128
        Gate.mask = dr.opaque(mi.UInt32, 0, 1)
        sample(s, a, -1)
        blocks = []
        times = []
        for i in range(24):
            views = []
            dt = 0
            for mask in (30, 24, 16, 0):
                Gate.mask = dr.opaque(mi.UInt32, mask, 1)
                im, t = sample(s, a, i)
                views.append(im.reshape(-1, 3))
                dt += t
            times.append(dt)
            blocks.append(
                np.diff(np.stack(views).astype(float), axis=0, prepend=np.zeros_like(views[:1]))
            )
            if i % 4 == 3:
                print(k, i, sum(times), flush=True)
        np.savez(
            folder / f"r135-gate-{k}.npz", layers=np.stack(blocks), times=times, seed=seed, pilot=a.pilot
        )


if __name__ == "__main__":
    run()
