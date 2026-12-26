"""Train one neural proposal per view. Mitsuba owns both PDFs and MIS."""

import time, json
import numpy as np

from pathlib import Path

groups = ("nightfill", "bay", "pool", "strip", "tube", "globe")


def controls(mi, s):
    params = mi.traverse(s)
    keys = [k for k in params.keys() if k.endswith(".sampling_weight")]
    names = [e.get_shape().id() if e.get_shape() else e.id() for e in s.emitters()]
    keys = [next(k for k in keys if k.startswith(name + ".")) for name in names]
    g = np.array(
        [next(i for i, x in enumerate(groups) if name.startswith(x)) for name in names]
    )
    w = np.array([params[k] for k in keys])
    w = w / w.sum()

    def apply(mult):
        q = w * mult[g]
        q = 0.9 * q / q.sum() + 0.1 * w
        for k, v in zip(keys, q):
            params[k] = float(v)
        params.update()
        actual = np.array(s.pdf_emitter(mi.UInt32(np.arange(len(w), dtype=np.uint32))))
        assert np.allclose(q, actual, atol=2e-6) and actual.min() > 0
        return np.bincount(g, actual)

    return apply


def learn(x, y):
    # Random hidden layer, ridge regression of log paired noise power.
    rng = np.random.default_rng(939)
    W = rng.normal(size=(6, 96)) * 0.47
    b = rng.normal(size=96)

    def h(z):
        return np.column_stack([np.tanh(z @ W + b), z])

    z = h(x)
    coef = np.linalg.solve(z.T @ z + np.eye(z.shape[1]) * 0.6, z.T @ (y - y.mean()))
    candidates = rng.uniform(-1.75, 1.75, (8192, 6))
    candidates -= candidates.mean(1, keepdims=True)
    scores = h(candidates) @ coef
    best = candidates[np.argsort(scores)[:64]].mean(0)
    return np.exp(best), dict(W=W, b=b, coef=coef, offset=y.mean())


def cached(mi, s, out):
    t = time.perf_counter()
    mult = np.array(
        json.loads(Path(__file__).with_name("counter93.json").read_text())["mult"]
    )
    probs = controls(mi, s)(mult)
    (out / "guide.json").write_text(
        json.dumps(
            dict(groups=groups, probs=probs.tolist(), seconds=time.perf_counter() - t)
        )
    )


def train_view(mi, scene, a):
    out = a.output
    t = time.perf_counter
    start = t()
    pilot = dict(
        scene, sensor=dict(scene["sensor"], film=dict(scene["sensor"]["film"]))
    )
    pilot["sensor"]["film"].update(width=192, height=108)
    small = mi.load_dict(pilot)
    change = controls(mi, small)
    rng = np.random.default_rng(93)
    x = rng.uniform(-1.8, 1.8, (64, 6))
    x -= x.mean(1, keepdims=True)

    def loss(mult, i):
        change(mult)
        u, v = [
            np.asarray(mi.render(small, spp=4, seed=930000 + 2 * i + j)).astype(float)
            for j in range(2)
        ]
        # Compression only for training loss, never path radiance.
        f = lambda im: np.arcsinh(im * 6000)
        return np.mean((f(u) - f(v)) ** 2) / 2

    y = np.log([loss(np.exp(z), i) for i, z in enumerate(x)])
    mult, model = learn(x, y)
    train = t() - start
    np.savez(out / "model.npz", x=x, y=y, mult=mult, **model)
    print("train", train, mult, flush=True)
    return mult, train


def run(mi, scene, a):
    out = a.output
    t = time.perf_counter
    if a.cached93:
        mult = np.array(
            json.loads(Path(__file__).with_name("counter93.json").read_text())["mult"]
        )
        train = 0.0
    else:
        mult, train = train_view(mi, scene, a)
    s = mi.load_dict(scene)
    change = controls(mi, s)
    base = np.ones(6)
    probs = [change(m).tolist() for m in (base, mult)]
    print(probs, flush=True)
    info = dict(
        deadline=13 if a.cached93 else None,
        train=train,
        groups=groups,
        probs=probs,
        rows=[],
    )

    # warm both modes
    def block(seed):
        film = s.sensors()[0].film()
        s.integrator().render(s, spp=4, seed=seed, develop=False)
        return np.array(film.storage(), copy=True)

    for i, m in enumerate((base, mult)):
        change(m)
        print("warm", block(935000 + i).shape, flush=True)
    for i, k in enumerate([0, 1, 1, 0, 1, 0, 0, 1]):
        t0 = t()
        change([base, mult][k])
        t1 = t()
        total = None
        n = 0
        while t() - t1 < 13:
            z = block((960000 if a.cached93 else 940000) + i * 1000 + n)
            if a.cached93 and t() - t0 >= 13:
                break
            assert z.shape == (1080, 1920, 4) and np.isfinite(z).all()
            if total is None:
                total = z.astype(float)
            else:
                total += z
            n += 1
        dt = t() - t1
        if not n:
            raise RuntimeError("No block within budget")
        row = [k, n * 4, dt, t1 - t0]
        print(row, flush=True)
        np.save(out / f"raw{i}.npy", total.astype("f"))
        info["rows"].append(row)
        (out / "run.json").write_text(json.dumps(info, indent=2))
