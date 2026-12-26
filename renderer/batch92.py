"""Split independent estimates into equal GPU chunks with distinct seeds."""

import numpy as np
import drjit as dr
import time, json


def render(mi, scene, args, i):
    size = args.batch or args.spp
    count = args.spp // size
    if count == 1:
        return np.asarray(mi.render(scene, spp=size, seed=args.seed + i))
    film = scene.sensors()[0].film()
    total = None
    for j in range(count):
        scene.integrator().render(
            scene, spp=size, seed=args.seed + i * count + j, develop=False
        )
        block = film.storage()
        assert block.shape[-1] == 4
        total = dr.copy(block) if total is None else total + block
        dr.eval(total)
    return np.asarray(total[:, :, :3] / total[:, :, 3:])


def benchmark(mi, scene, args):
    rows = []
    args.spp = 128
    args.batch = 16
    mi.render(scene, spp=16, seed=91999).numpy()
    for step, size in enumerate([128, 16, 16, 128, 16, 128, 128, 16]):
        args.batch = size
        start = time.perf_counter()
        x = render(mi, scene, args, step + 1)
        dt = time.perf_counter() - start
        assert np.isfinite(x).all()
        row = [size, dt, float(x.mean())]
        print(row, flush=True)
        rows.append(row)
        np.save(args.output / f"bench-{step}.npy", x)
        (args.output / "bench.json").write_text(json.dumps(rows))
