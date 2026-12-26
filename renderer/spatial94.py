"""Per-camera-hit world-space proposal; use native volpath for the entire path."""

import json, time
from pathlib import Path
import numpy as np
import drjit as dr
from guide93 import controls, learn


def train(mi, s, folder):
    sensor = s.sensors()[0]
    y, x = np.indices((108, 192), dtype=np.float32)
    ray, _ = sensor.sample_ray(
        0,
        0.5,
        mi.Point2f((x.ravel() + 0.5) / 192, (y.ravel() + 0.5) / 108),
        mi.Point2f(0.5),
    )
    hit = s.ray_intersect(ray)
    p = np.array(hit.p).T
    valid = np.array(hit.is_valid()) & np.isfinite(p).all(1)
    print(
        "hits", valid.mean(), np.percentile(p[valid], [10, 50, 90], axis=0), flush=True
    )
    change = controls(mi, s)
    rng = np.random.default_rng(94)
    x = rng.uniform(-2.7, 2.7, (64, 6))
    x -= x.mean(1, keepdims=True)
    losses = []
    for i, z in enumerate(x):
        change(np.exp(z))
        a, b = [
            np.arcsinh(np.asarray(mi.render(s, spp=4, seed=1040000 + i * 2 + j)) * 6000)
            for j in range(2)
        ]
        losses.append(((a - b) ** 2).mean(2).ravel() / 2)
        if i % 16 == 0:
            print("pilot", i, flush=True)
    np.savez(folder / "pilot.npz", x=x, p=p, valid=valid, losses=losses)


def run(mi, scene, a):
    out = a.output
    if a.spatial94 == "train":
        t = time.perf_counter()
        pilot = dict(
            scene,
            sensor=dict(
                scene["sensor"],
                film=dict(scene["sensor"]["film"], width=192, height=108),
            ),
        )
        train(mi, mi.load_dict(pilot), out)
        (out / "counter94.json").write_text(
            json.dumps(fit(out / "pilot.npz"), indent=2)
        )
        print("pilot time", time.perf_counter() - t, flush=True)
        return
    s = mi.load_dict(scene)
    if a.spatial94 == "bench":
        bench(mi, s, a)
        return
    model = json.loads(Path(__file__).with_name("counter94.json").read_text())
    change = controls(mi, s)
    for i in range(a.passes):
        total = None
        for j in range(0, a.spp, 4):
            z = draw(
                mi,
                s,
                change,
                model["centers"],
                model["mult"],
                min(4, a.spp - j),
                a.seed + (i * a.spp + j) * 10,
            )
            assert np.isfinite(z).all()
            total = z.astype(float) if total is None else total + z
        img = (total[:, :, :3] / total[:, :, 3:]).astype("f")
        np.save(out / f"pass-{a.seed + i}.npy", img)
        mi.Bitmap(img).write(str(out / f"pass-{a.seed + i}.exr"))


def fit(data):
    d = np.load(data)
    x, p, valid, loss = [d[k] for k in ("x", "p", "valid", "losses")]
    centers = np.array([[-4.0, 2, 1.5], [-1.0, 4.0, 1.5], [-1, 1, 0.0]])
    for _ in range(20):
        label = ((p[:, None, :] - centers) ** 2).sum(2).argmin(1)
        centers = np.stack([p[(label == j) & valid].mean(0) for j in range(3)])
    models = []
    targets = []
    # Same random hidden layer as 93, optimize over a wider range.
    for j in range(3):
        y = np.log(loss[:, (label == j) & valid].mean(1))
        m, _ = learn(x / 1.5, y)
        models.append(m**1.5)
        targets.append(y)
    return dict(
        centers=centers.tolist(),
        mult=np.array(models).tolist(),
        loss=np.array(targets).tolist(),
    )


def draw(mi, s, change, centers, mults, spp, seed):
    sensor = s.sensors()[0]
    film = sensor.film()
    w, h = map(int, film.size())
    n = w * h * spp
    sampler = mi.load_dict(dict(type="independent"))
    sampler.seed(seed, n)
    idx = dr.arange(mi.UInt32, n) // spp
    pos = mi.Point2f(idx % w, idx // w) + sampler.next_2d()
    ray, weight = sensor.sample_ray(
        0, sampler.next_1d(), pos / mi.Vector2f(w, h), mi.Point2f(0.5)
    )
    dr.eval(ray, pos, weight)
    if centers is not None:
        si = s.ray_intersect(ray)
        dist = [dr.squared_norm(si.p - mi.Point3f(*c)) for c in centers]
        tag = mi.UInt32(0)
        best = dist[0]
        for j in range(1, len(dist)):
            tag = dr.select(dist[j] < best, j, tag)
            best = dr.minimum(best, dist[j])
        tag = dr.select(si.is_valid(), tag, 0)
        dr.eval(tag)
    film.prepare([])
    block = film.create_block()
    for j, m in enumerate(mults):
        change(np.asarray(m))
        r, xy, beta = ray, pos, weight
        if centers is not None:
            ii = dr.compress(tag == j)
            if not dr.width(ii):
                continue
            r = dr.gather(mi.Ray3f, ray, ii)
            xy = dr.gather(mi.Point2f, pos, ii)
            beta = dr.gather(mi.Spectrum, weight, ii)
        sampler.seed(seed + 1 + j, dr.width(r))
        L = s.integrator().sample(s, sampler, r)[0]
        rgb = mi.spectrum_to_srgb(L * beta, r.wavelengths)
        # Retry only invalid continuations, preserving camera sample and wavelength.
        bad = dr.compress(~dr.all(dr.isfinite(rgb)))
        if dr.width(bad):
            print("retry", seed, j, dr.width(bad), flush=True)
            rr = dr.gather(mi.Ray3f, r, bad)
            sampler.seed(seed + 6 + j, dr.width(bad))
            alt = s.integrator().sample(s, sampler, rr)[0]
            alt = mi.spectrum_to_srgb(
                alt * dr.gather(mi.Spectrum, beta, bad), rr.wavelengths
            )
            dr.scatter(rgb, alt, bad)
        block.put(xy, [rgb.x, rgb.y, rgb.z, mi.Float(1)])
        dr.eval(block.tensor())
    film.put_block(block)
    return np.array(film.storage(), copy=True)


def bench(mi, s, a):
    change = controls(mi, s)
    model = json.loads(Path(__file__).with_name("counter94.json").read_text())
    fixed = json.loads(Path(__file__).with_name("counter93.json").read_text())["mult"]
    modes = [(None, [fixed]), (model["centers"], model["mult"])]
    for k in [0, 1]:
        z = draw(mi, s, change, *modes[k], 4, 1200000 + k * 10)
        print("test", k, z.shape, (z[:, :, :3] / z[:, :, 3:]).mean(), flush=True)

    info = dict(
        rows=[],
        deadline=9,
        groups=[[change(np.array(m)).tolist() for m in ms] for _, ms in modes],
    )
    for i, k in enumerate([0, 1, 1, 0, 1, 0, 0, 1]):
        total = None
        accepted = None
        times = []
        count = 0
        start = time.perf_counter()
        if k == 0:
            change(np.asarray(fixed))
        while len(times) < 4 or times[-1] < 9:
            z = draw(
                mi,
                s,
                change if k else lambda m: None,
                *modes[k],
                4,
                1310000 + i * 1000 + len(times) * 10,
            )
            assert np.isfinite(z).all() and z[:, :, 3].min() > 0, (
                i,
                len(times),
                np.sum(~np.isfinite(z)),
                z[:, :, 3].min(),
            )
            total = z.copy() if total is None else total + z
            times.append(time.perf_counter() - start)
            if len(times) == 4:
                equal = total.copy()
            if times[-1] <= 9:
                count = len(times)
                accepted = total.copy()
        assert count > 0
        for name, frame in [("spp", equal), ("time", accepted)]:
            np.save(a.output / f"{name}{i}.npy", frame)
        info["rows"].append([k, count * 4, times])
        print(i, k, count, times, flush=True)
        (a.output / "run.json").write_text(json.dumps(info, indent=2))
