"""Interleaved paired budget. Timer covers render and host readback, not file output."""

import time, json, sys
import numpy as np
from types import SimpleNamespace
from tea131 import base, mi, folder, build


def race(budget=90.0, name="race", patch=None, spp=32, seed=87100, grain=True):
    props = json.loads((folder / "t130-light.json").read_bytes())
    for k in ("setup", "seconds"):
        props.pop(k)
    props.update(
        spp=spp, seed=seed, patch=patch, brush=grain, grain=grain, mis=False, measured=0.18, route="all"
    )
    base.flame.register(model="zoned", ch_scale=props["ch"], bent=True)
    pair = []
    for i in (0, 1):
        start = time.perf_counter()
        a = SimpleNamespace(**props)
        a.mix = (0.0, 0.32)[i]
        a.name = "q131-" + name + str(i)
        scene = mi.load_dict(build(a))
        base.office_light.prepare_scene(scene)
        a.setup = time.perf_counter() - start

        def shot(s, seed):
            tic = time.perf_counter()
            x = np.array(mi.render(s, seed=seed, spp=spp))
            dt = time.perf_counter() - tic
            assert np.isfinite(x).all()
            return x, dt

        a.warm = shot(scene, seed - 1)[1]
        a.seconds = []
        pair.append((a, scene))
        print("ready", a.name, a.setup, a.warm, flush=True)
    step = 0
    while any(sum(a.seconds) < budget for a, s in pair):
        for idx in (step % 2, 1 - step % 2):
            a, s = pair[idx]
            if sum(a.seconds) >= budget:
                continue
            x, dt = shot(s, seed + step)
            a.seconds.append(dt)
            if sum(a.seconds) < budget:
                np.save(folder / f"{a.name}-pass-{step:03d}.npy", x)
            if step % 8 == 0:
                print(a.name, step, round(sum(a.seconds), 3), flush=True)
        step += 1
    for a, s in pair:
        a.budget = budget
        a.rejected = a.seconds.pop()
        a.blocks = len(a.seconds)
        a.even = a.blocks // 2 * 2
        assert sum(a.seconds) < budget <= sum(a.seconds) + a.rejected and a.even >= 4
        accum = [0.0, 0.0]
        for j in range(a.blocks):
            accum[j % 2] += np.float64(np.load(folder / f"{a.name}-pass-{j:03d}.npy"))
        for k, img in [
            ("mean", sum(accum) / a.blocks),
            ("a", accum[0] / ((a.blocks + 1) // 2)),
            ("b", accum[1] / (a.blocks // 2)),
        ]:
            np.save(folder / f"{a.name}-{k}.npy", np.float32(img))
        (folder / (a.name + ".json")).write_text(json.dumps(vars(a), indent=2))
        print("completed", a.name, a.blocks, sum(a.seconds), flush=True)


if __name__ == "__main__":
    if "--crop" in sys.argv:
        race(48.0, "local", [912, 672, 320, 128], 512, 88100)
    elif "--spoon" in sys.argv:
        race(16.0, "plain", [1136, 912, 480, 160], 128, 89100, False)
    else:
        race()
