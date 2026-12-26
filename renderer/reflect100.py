"""Timed counter study, with unchanged front trim and a folded-back diffuser."""

import itertools
import numpy as np
import json, time
from proposal99 import apply
from glints99 import probe
from design98 import spd


def fold(d, T):
    length = np.hypot(0.028, 0.070)
    for i, x in enumerate([-3.78, -2.17, -0.53, 0.97]):
        for j, z in enumerate([1.06, 1.57, 2.08]):
            key = f"stripPost{i}_{j}"
            rot = np.degrees(np.arctan2(0.070, 0.028)) * (1 if i < 3 else -1)
            pose = (
                T.translate([x, 4.514, z])
                @ T.rotate([0, 0, 1], rot)
                @ T.rotate([1, 0, 0], -90)
                @ T.scale([length / 2, 0.196, 1])
            )
            lamp = d[key]
            # Supply a two-sided reflector so the back of a strip isn't black.
            finish = dict(type="twosided", bsdf=d[f"upright{i}"]["bsdf"])
            d[key] = dict(
                lamp,
                to_world=pose,
                bsdf=finish,
                emitter=dict(
                    lamp["emitter"], radiance=spd(3500, 0.025 * 0.020 / length)
                ),
            )


def crop_sensor(mi, scene, sampler="stratified"):
    # Match the original projection; discard four pixels along every crop edge.
    sensor = scene["sensor"]
    film = dict(
        sensor["film"],
        crop_offset_x=996,
        crop_offset_y=180,
        crop_width=924,
        crop_height=352,
    )
    crop = mi.load_dict(
        dict(sensor, film=film, sampler=dict(type=sampler, sample_count=4))
    )

    return crop


def sample(mi, s, crop, seed):
    y = np.array(mi.render(s, spp=4, seed=seed))
    if crop is not None:
        z = np.array(mi.render(s, sensor=crop, spp=4, seed=seed + 1000000))
        part = y[184:528, 1000:1916]
        part[:] = (part + z[4:-4, 4:-4]) * 0.5
    return y


def fixed(mi, s, a, i, crop):
    n = a.spp // 4
    total = np.zeros((1080, 1920, 3), dtype="f")
    for j in range(n):
        total += sample(mi, s, crop, a.seed + i * n + j)
    return total / n


def run(mi, scene, a, T):
    out = a.output
    cases = {}
    for name in ["fold"] if a.control100 else ["old", "fold"]:
        p = out / name
        p.mkdir()
        d = scene.copy()
        if name == "fold":
            fold(d, T)
        s = mi.load_dict(d)
        apply(mi, s, p)
        cases[name] = s
    crop = crop_sensor(mi, scene, "independent" if a.control100 else "stratified")

    def batch(k, seed):
        s = cases["old" if k == "old" else "fold"]
        return sample(mi, s, crop if k == "focus" else None, seed)

    names = ["focus"] if a.control100 else ["old", "fold", "focus"]
    (out / "focus").mkdir()
    for k in names:
        y = batch(k, 123)
        assert y.shape == (1080, 1920, 3) and np.isfinite(y).all()
        print("warm", k, y.mean(), flush=True)
    if not a.control100:
        probe(mi, cases["fold"], out / "fold")
        probe(mi, cases["old"], out / "old")
    rows = []

    for i, order in enumerate(
        [names] * 6 if a.control100 else itertools.permutations(names)
    ):
        for k in order:
            total = np.zeros_like(y)
            n = 0
            start = time.perf_counter()
            while True:
                y = batch(k, 220000 + 100 * i + n)
                dt = time.perf_counter() - start
                if dt > 9:
                    break
                total += y
                n += 1
                last = dt
            assert n and np.isfinite(total).all()
            np.save(out / k / f"{i}.npy", total / n)
            rows.append([k, i, n, last, dt])
            print(rows[-1], flush=True)
            (out / "timing.json").write_text(json.dumps(rows, indent=2))
