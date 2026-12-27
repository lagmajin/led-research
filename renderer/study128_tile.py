"""Fixed sensor crops. The full lens, FOV, transforms and sample filter are unchanged."""

import argparse
import json
import time
from types import SimpleNamespace
import numpy as np
from candle128 import mi, office_light, flame, build, folder
from study128_display import XYZ

TILES = {
    "wax": (754, 32, 80, 272),
    "pot": (1352, 532, 224, 160),
    "rim": (920, 672, 336, 128),
    "wood": (1520, 865, 336, 176),
    "ground": (876, 510, 160, 176),
}


def run(label, parent, tile, depth, kind, sampler, seed, spp, n):
    start = time.perf_counter()
    meta = json.loads((folder / (parent + ".json")).read_bytes())
    a = SimpleNamespace(**meta)
    a.depth = depth
    if n < 2 or n % 2:
        raise ValueError("The A/B estimates require an even sample block count.")
    assert a.width == 1920 and not a.off and a.source == "zoned" and a.bent
    flame.register(model=a.source, ch_scale=a.ch, bent=a.bent)
    x, y, w, h = TILES[tile]
    inputs = build(a)
    inputs["integrator"]["type"] = kind
    inputs["sensor"]["film"].update(crop_offset_x=x, crop_offset_y=y, crop_width=w, crop_height=h)
    inputs["sensor"]["sampler"] = dict(type=sampler, sample_count=spp)
    scene = mi.load_dict(inputs)
    office_light.prepare_scene(scene)
    sensor = scene.sensors()[0]
    assert sensor.sampler().sample_count() == spp
    assert tuple(sensor.film().size()) == (1920, 1080)
    assert tuple(sensor.film().crop_size()) == (w, h) and tuple(sensor.film().crop_offset()) == (x, y)
    setup = time.perf_counter() - start
    print(label, "setup", round(setup, 3), "s", flush=True)
    even = np.zeros((h, w, 3), float)
    odd = np.zeros_like(even)
    hist = []
    seconds = []
    for j in range(n):
        start = time.perf_counter()
        val = np.array(mi.render(scene, seed=seed + j, spp=spp))
        seconds.append(time.perf_counter() - start)
        assert val.shape == (h, w, 3) and np.all(np.isfinite(val))
        if j % 2:
            odd += val
        else:
            even += val
        lum = val @ XYZ[1]
        summaries = [float(lum.mean())]
        if tile == "wax":
            for y1, y2 in [(40, 105), (112, 138), (145, 180), (180, 213), (213, 269)]:
                summaries.append(float(lum[y1 - y : y2 - y, 780 - x : 810 - x].mean()))
        hist.append(summaries)
        if not j or (j + 1) % 8 == 0 or j + 1 == n:
            print(label, j + 1, "/", n, "elapsed %.3f" % sum(seconds), np.mean(hist, axis=0), flush=True)
    for key, img in (("a", even * 2), ("b", odd * 2), ("mean", even + odd)):
        np.save(folder / f"{label}-{key}.npy", np.float32(img / n))
    info = dict(
        parent=parent,
        tile=tile,
        rectangle=TILES[tile],
        sampler=sampler,
        seed=seed,
        spp=spp,
        blocks=n,
        integrator=kind,
        depth=depth,
        seconds=seconds,
        setup=setup,
        hist=hist,
    )
    (folder / f"{label}.json").write_text(json.dumps(info, indent=2))
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("label")
    p.add_argument("--parent", default="cafe-fine")
    p.add_argument("--tile", choices=list(TILES), default="wax")
    p.add_argument("--depth", type=int, default=24)
    p.add_argument("--kind", choices=["volpath", "volpathmis"], default="volpath")
    p.add_argument(
        "--sampler",
        choices=["independent", "multijitter", "ldsampler", "stratified"],
        default="independent",
    )
    p.add_argument("--seed", type=int, default=31400)
    p.add_argument("--spp", type=int, default=256)
    p.add_argument("--blocks", type=int, default=16)
    a = p.parse_args()
    if not all(x and all(ch.isalnum() or ch in "-_" for ch in x) for x in (a.label, a.parent)):
        p.error("Only use capture names here.")
    if a.blocks < 2 or a.blocks % 2 or a.spp < 1 or (a.depth < 1 and a.depth != -1) or a.seed < 0:
        p.error("Use positive depth or -1, positive spp, even number of blocks and nonnegative seed.")
    run(a.label, a.parent, a.tile, a.depth, a.kind, a.sampler, a.seed, a.spp, a.blocks)
