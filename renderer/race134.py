"""Compare equal-slot adaptive and uniform sampling, including the pilot in V."""

from pack133 import base, setup, sample, folder
from study128_display import XYZ
import numpy as np
import time, json
from copy import copy


class Plan:
    def prepare(self, index):
        self.index = index
        self.uniform = np.repeat(index, 4)
        return self.uniform

    def adapt(self, pilot, regularize=False):
        # Four independent groups of 32 samples per pixel
        values = pilot.reshape(-1, 4, 3) @ XYZ[1]
        sigma = values.std(axis=1, ddof=1)
        x, y = self.index % 1920, self.index // 1920
        center = (x >= 1000) & (x < 1140) & (y >= 740) & (y < 765)
        assert center.sum() == 3500
        floor = np.where(center, 5, 2)
        # Stabilize heavy-tailed pilot. Keep a nonzero floor even at zero variance.
        s = np.minimum(sigma, np.quantile(sigma, 0.95))
        if regularize:
            # Shrink noisy per-pixel estimates toward local 5x5 RMS
            ix = (y - 690) * 320 + x - 910
            grid = np.full(320 * 110, np.nan)
            grid[ix] = s * s
            offsets = np.arange(-2, 3)
            hood = ix[:, None, None] + offsets[:, None] * 320 + offsets
            s = np.sqrt(0.25 * s * s + 0.75 * np.nanmean(grid[hood], axis=(1, 2)))
            s[center] *= 1.4
        assert s.sum() > 0
        # Integer greedy allocation by marginal variance drop with capped demand
        levels = floor[:, None] + np.arange(10)
        gain = s[:, None] ** 2 / (levels * (levels + 1))
        left = len(self.uniform) - floor.sum()
        picks = np.argpartition(-gain.ravel(), left)[:left] // 10
        self.count = floor + np.bincount(picks, minlength=len(floor))
        self.sigma = sigma
        self.adaptive = np.repeat(self.index, self.count)
        self.replace(self.adaptive)


def run():
    base.flame.register(model="zoned", ch_scale=0.022, bent=True)
    plan = Plan()
    s, t = setup("T", plan)
    e, b = setup("E")
    t.spp = 128
    b.spp = 512
    t.seed = b.seed = 134900
    t.name = "r134-T"
    b.name = "r134-E"
    v = copy(t)
    v.name = "r134-V"
    v.times = []
    for scene, a in [(s, t), (e, b), (s, t), (e, b)]:
        _, a.warm = sample(scene, a, -1)
    pilot = copy(t)
    pilot.spp = 32
    sample(s, pilot, -2)
    start = time.perf_counter()
    x, _ = sample(s, pilot, 5000)
    plan.adapt(x)
    v.pilot += time.perf_counter() - start
    print("pilot", v.pilot, flush=True)
    np.savez(folder / "r134-plan.npz", ids=plan.index, sigma=plan.sigma, count=plan.count)
    pairs = [(s, v, plan.adaptive), (s, t, plan.uniform), (e, b, None)]
    i = 0
    while any(sum(a.times) < 21 for _, a, _ in pairs):
        for scene, a, ids in pairs[:: (-1) ** i]:
            if sum(a.times) >= 21:
                continue
            if ids is not None:
                plan.replace(ids)
            x, dt = sample(scene, a, i)
            a.times.append(dt)
            np.save(folder / f"{a.name}-{i:03}.npy", x)
            print(a.name, i, round(sum(a.times), 3), x.mean(), flush=True)
        i += 1
    for _, a, _ in pairs:
        (folder / (a.name + ".json")).write_text(json.dumps(vars(a)))


if __name__ == "__main__":
    run()
