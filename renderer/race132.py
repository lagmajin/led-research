"""Interleave full-frame and patch captures. Composite using time-accounted prefixes."""

import json, time
from types import SimpleNamespace
import numpy as np
from tea131 import base, mi, folder, build

RECT = [928, 704, 288, 80]
PROFILE = (0.00016, 0.0018, 0.77)


def config(i):
    c = json.loads((folder / "t130-light.json").read_bytes())
    c.pop("seconds")
    c.pop("setup")
    c.update(
        name="r132-" + i,
        brush=True,
        grain=True,
        measured=0.18,
        route="all",
        mis=False,
        seed=132500,
        spp=32,
        mix=0.0,
        patch=None,
        guide_name="guide132" + i,
    )
    if i == "B":
        c.update(mix=0.32)
    if i in ("C", "D", "E"):
        c.update(mix=0.32, profile=PROFILE)
    if i in ("D", "P"):
        c.update(spp=512, seed=137500, patch=RECT)
    if i == "E":
        c.update(spp=1024, seed=140500, patch=[990, 732, 160, 40], mis=True)
    return SimpleNamespace(**c)


def ready(a):
    t = time.perf_counter()
    scene = mi.load_dict(build(a))
    base.office_light.prepare_scene(scene)
    a.setup = time.perf_counter() - t
    a.times = []
    return scene


def sample(s, a, idx):
    t = time.perf_counter()
    v = np.array(mi.render(s, seed=a.seed + idx, spp=a.spp))
    dt = time.perf_counter() - t
    assert np.isfinite(v).all()
    return v, dt


def run(arms="ABC", limit=60, series=132):
    base.flame.register(model="zoned", ch_scale=0.022, bent=True)
    pairs = []
    for kind in arms:
        a = config(kind)
        if series in (133, 134):
            a.name = f"r{series}-" + kind
            a.seed = series * 1000 + 500
        s = ready(a)
        _, a.warm = sample(s, a, -1)
        a.limit = limit
        pairs.append((s, a))
        print("ready", a.name, a.setup, a.warm, flush=True)
    i = 0
    while any(sum(a.times) < limit for _, a in pairs):
        order = list(range(len(pairs)))
        if (i // len(pairs)) % 2:
            order.reverse()
        for j in order[i % len(order) :] + order[: i % len(order)]:
            s, a = pairs[j]
            if sum(a.times) >= limit:
                continue
            v, dt = sample(s, a, i)
            a.times.append(dt)
            if sum(a.times) < limit:
                np.save(folder / f"{a.name}-{i:03d}.npy", v)
            if i % 4 == 0:
                print(a.name, i + 1, round(sum(a.times), 2), flush=True)
        i += 1
    for _, a in pairs:
        assert len(a.times) >= 4
        print(a.name, len(a.times) - 1, sum(a.times[:-1]), flush=True)
        (folder / (a.name + ".json")).write_text(json.dumps(vars(a), indent=2))


if __name__ == "__main__":
    import sys

    if "--patch" in sys.argv:
        run("DP", 24.0)
    elif "--focus" in sys.argv:
        run("E", 24.0)
    else:
        run()
