"""Trace camera samples explicitly until first water exit and record actual sampled events.
Diagnostic geometry statistics only. No weighting, RR, absorption or connection estimates here.
"""

import csv, json
from collections import Counter
from events132 import mi, dr, config, base, build, folder, event, EXT, OUT
import numpy as np


def trace(arm, spp=16, tir=None):
    a = config(arm)
    prefix="r132" if tir is None else "r133"
    if tir is not None:
        from tea131 import offset
        from tir133 import detector
        detect=detector(offset("cup_small_01",True)+.0528)
        a.tir=tir
        confusion=np.zeros((2,2),int)
    a.explicit_cup = True
    a.patch = [1000, 740, 140, 25]
    base.flame.register(model="zoned", ch_scale=0.022, bent=True)
    desc = build(a)
    scene = mi.load_dict(desc)
    base.office_light.prepare_scene(scene)
    sensor = scene.sensors()[0]
    (water,) = [m for m in scene.shapes() if m.id() == "liquid130"]
    (cup,) = [
        m for m in scene.shapes() if "cup_small_01" in str(desc.get(m.id(), {}).get("filename", ""))
    ]
    (fire,) = [m for m in scene.shapes() if m.id().startswith("burner_")]
    n = 140 * 25 * spp
    pix = np.arange(n) // spp
    rng = np.random.default_rng(132814)

    def uni(size):
        return rng.random(size, dtype=np.float32)

    uv = mi.Point2f(mi.Float((pix % 140 + uni(n)) / 140), mi.Float((pix // 140 + uni(n)) / 25))
    ray, _ = sensor.sample_ray(
        mi.Float(0.0), mi.Float(uni(n)), uv, mi.Point2f(mi.Float(uni(n)), mi.Float(uni(n)))
    )
    history = np.zeros((n, 64), np.uint8)
    incidence = np.zeros((n, 64), np.float32)
    length = np.zeros(n, dtype=float)
    hit = np.zeros(n, dtype=np.uint8)
    first = np.zeros(n, dtype=float)
    ids = np.arange(n)
    ctx = mi.BSDFContext()
    for j in range(64):
        if not len(ids):
            break
        si = scene.ray_intersect(ray)
        wet = si.shape == mi.ShapePtr(water)
        ceramic = si.shape == mi.ShapePtr(cup)
        flame = si.shape == mi.ShapePtr(fire)
        ok = si.is_valid() & (wet | ceramic)
        k = len(ids)
        b, w = si.bsdf().sample(
            ctx, si, mi.Float(uni(k)), mi.Point2f(mi.Float(uni(k)), mi.Float(uni(k))), ok
        )
        code = dr.select(wet, event(si, b), dr.select(ceramic, mi.UInt32(3), mi.UInt32(7)))
        nxt = si.spawn_ray(si.to_world(b.wo))
        dr.eval(code, nxt, b.pdf, si.wi.z, si.t, flame)
        tokens = np.asarray(code).copy()
        distance = np.asarray(si.t)
        if j == 0:
            first[:] = distance
        prev = history[ids, j - 1] if j else np.zeros(k)
        if tir is not None:
            wall=np.asarray(ceramic)
            np.add.at(confusion,((prev[wall]==16).astype(int),np.asarray(detect(si))[wall].astype(int)),1)
        terminal = (prev == EXT) | (prev == OUT)
        hit[ids[terminal]] = np.asarray(flame)[terminal]
        tokens[terminal] = np.where(np.asarray(flame)[terminal], 5, 6)
        dead = (np.asarray(b.pdf) <= 0) & ~terminal
        tokens[dead] = 7
        if j:
            length[ids[~terminal & ~dead]] += distance[~terminal & ~dead]
        history[ids, j] = tokens
        incidence[ids, j] = np.asarray(si.wi.z)
        keep = ~(terminal | dead)
        ids = ids[keep]
        if not len(ids):
            break
        ray = dr.gather(mi.Ray3f, nxt, mi.UInt32(np.flatnonzero(keep)))
    names = {1: "R", 2: "E", 3: "W", 4: "X", 5: "F", 6: "-", 7: "?", 8: "I", 16: "T"}
    counts = Counter()
    examples = {}
    for i, row in enumerate(history):
        t = row[row != 0]
        seq = "".join(names[k] for k in t)
        counts[seq] += 1
        examples.setdefault(
            seq,
            [
                i,
                int(pix[i] % 140 + 1000),
                int(pix[i] // 140 + 740),
                float(length[i] * 1000),
                [float(incidence[i, j]) for j, v in enumerate(t) if v in (1, 2, 4, 8, 16)],
            ],
        )
    np.savez_compressed(
        folder / f"{prefix}-trace-{arm}.npz",
        history=history,
        cosines=incidence,
        length=length,
        first=first,
        pixel=pix,
    )
    with open(folder / f"{prefix}-trace-{arm}.csv", "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(["sample", "x", "y", "events", "segment_mm", "cosines"])
        for i, row in enumerate(history):
            t = row[row != 0]
            out.writerow(
                [
                    i,
                    1000 + pix[i] % 140,
                    740 + pix[i] // 140,
                    "".join(names[k] for k in t),
                    round(length[i] * 1000, 5),
                    " ".join(f"{incidence[i, j]:.6f}" for j, v in enumerate(t) if v in (1, 2, 4, 8, 16)),
                ]
            )
    result = dict(
        n=n,
        spp=spp,
        unfinished=len(ids),
        first_range=[float(first.min()), float(first.max())],
        first_water=int(np.isin(history[:, 0], [1, 2]).sum()),
        hit=int(hit.sum()),
        counts=dict(counts.most_common()),
        examples={
            k: examples[k] for k in counts if k in ("R-", "EWX-", "EWXF", "EWTWX-", "EWIWX-", "EWTWXF")
        },
    )
    if tir is not None:result["confusion"]=confusion.tolist()
    print(arm, n, len(ids), result["first_range"], hit.sum(), counts.most_common(10), flush=True)
    (folder / f"{prefix}-trace-{arm}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    import sys

    trace(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
