import day142 as old
from day141 import mi, dr, np, d, register
from pathlib import Path
import time, sys
from day141_render import frame

out = Path(__file__).parent / "output143"
out.mkdir(exist_ok=True)


def patches():
    bands = []
    for suffix, idx in [("", 1), ("f", 126)]:
        lines = (out.parent / f"patch143{suffix}.tmp").read_text().splitlines()
        a = np.array(
            [s.split(",")[-2:] for s in lines if f"2015-03-08 10:12:43 CET,1,FALSE,{idx}," in s], float
        )
        assert np.array_equal(a[:, 0], np.arange(360, 801))
        bands.append(a[20:421, 1])
    return np.array(bands)


class Color(old.prev.Sky):
    def spectral(self, w, wl):
        f = dr.clip((w.z - 0.10452846) / (0.80901699 - 0.10452846), 0, 1)
        value = mi.Spectrum(0)
        for i in range(4):
            t = dr.clip(wl[i] - 380, 0, 400)
            k = mi.UInt32(t)

            def lookup(j):
                return dr.lerp(dr.gather(mi.Float, self.lo, j), dr.gather(mi.Float, self.hi, j), f)

            value[i] = dr.lerp(lookup(k), lookup(dr.minimum(k + 1, 400)), t - k)
        return self(w) * value

    def set(self, a, spd, bands):
        self.values = mi.Float(a.astype("f").ravel())
        z = (np.arange(len(a)) + 0.5) / len(a)
        m = np.average(
            np.clip((z - 0.10452846) / (0.80901699 - 0.10452846), 0, 1), weights=z * a.mean(1)
        )
        low, high = bands / (bands @ (old.W * spd))[:, None]
        mean = (1 - m) * low + m * high
        assert np.allclose((1 - m) * low / mean + m * high / mean, 1)
        self.lo, self.hi = mi.Float(low / mean), mi.Float(high / mean)


def details(obj):
    del obj["Trees"]
    for k, r in dict(
        bark=0.11,
        leaf0=0.07,
        leaf1=0.12,
        leaf2=0.17,
        frame=0.16,
        sill=0.52,
        bay0=0.012,
        bay1=0.036,
        bay2=0.075,
    ).items():
        bs = dict(type="diffuse", reflectance=r)
        if k.startswith("bay"):
            bs = dict(type="plastic", diffuse_reflectance=r)
        if k.startswith("leaf"):
            bs["reflectance"] = d.sp(r * (0.5 + 0.65 * np.exp(-(((d.nm - 550) / 43) ** 2))))
        obj[k] = dict(
            type="ply", filename=str(out / (k + ".ply")), bsdf=dict(type="twosided", material=bs)
        )


def prepare(mode, meters, *, customize=None, suffix="", source=old.inputs):
    color = Color()
    bands = patches()
    tag = "color143" + str(mode) + str(int(meters)) + suffix
    register(mi, color, tag, asymmetric=True)

    def setup(obj):
        old.prev.modify(obj)
        if mode >= 2:
            details(obj)
        obj["sky"]["type"] = tag
        if customize is not None:
            customize(obj)

    sc = d.scene(12, meters=meters, modify=setup)
    sky = mi.traverse(next(e for e in sc.emitters() if e.id() == "sky").nested)
    sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))

    def update(h, day=7):
        diff, beam, w = source(day, h)
        g, D, B = old.record("SkyIrradiance", day, h)
        a = old.prev.sky(day, h, exclude=B > 100)
        if mode != 0 and not (mode == 4 and w[0] <= 0):
            fixed, b0, _ = old.prev.data(day, h)
            fixed = old.prev.split(fixed, b0, w)[0]
            f = np.clip(D / g, 0, 1)
            if mode == 4:
                f = 1 - (1 - f) * np.clip(2 * w[0], 0, 1)
            if mode == 3:
                f = np.clip(3 * f - 0.5, 0, 1)
            diff = diff * f + fixed * (1 - f)
        color.set(a, diff, bands if mode != 1 else np.ones_like(bands))
        sky["radiance.values"] = mi.Float(diff / np.pi)
        sky.update()
        sun["irradiance.values"] = mi.Float(np.maximum(1e-16, beam))
        sun["to_world"] = d.T.look_at(origin=[0, 0, 0], target=(-w).tolist(), up=[0, 0, 1])
        sun.update()

    return sc, update


if __name__ == "__main__":
    for m in map(int, sys.argv[2:]):
        test = sys.argv[1] == "test"
        sc, update = prepare(m, test)
        rows = []
        for h in range(10, 17) if test else [10, 15, 12]:
            update(h)
            if test:
                v = old.prev.meter(sc, 262144, 142)
                print(m, h, v[:, 1], flush=True)
                rows.extend([[h, i + 1, *x] for i, x in enumerate(v)])
            else:
                frame(sc, f"m{m}_{h}", out, time.perf_counter())
        if test:
            if m in (3, 4):
                for day, h in old.prev.cases:
                    update(h, day)
                    rows.extend([[h, i + 1, *x] for i, x in enumerate(old.prev.meter(sc, 262144, 142))])
            np.savetxt(out / f"m{m}.csv", rows, delimiter=",")
