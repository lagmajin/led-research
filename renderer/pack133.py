"""Fixed geometry pilot and packed box-filtered film."""

from race132 import config, base, mi, folder, build, sample, ready
import drjit as dr
import json, time, sys
import numpy as np


def setup(k, packed=None, gate=False):
    a = config("C" if gate and k == "C" else "E")
    a.name = "r133-" + k
    a.guide_name = "guide133" + k
    a.seed = 133900
    a.spp = 512
    if k == "T":
        a.tir = 0.56
    if k == "E":
        return ready(a), a
    a.patch = None
    desc = build(a)
    scene = mi.load_dict(desc)
    cam = scene.sensors()[0]
    (water,) = [x for x in scene.shapes() if x.id() == "liquid130"]
    start = time.perf_counter()
    yy, xx = np.mgrid[690:800, 910:1230]
    rng = np.random.default_rng(133)

    def u():
        return mi.Float(rng.random(xx.size * 8, dtype=np.float32))

    px, py = [mi.Float(np.repeat(x.ravel(), 8)) for x in (xx, yy)]
    ray, _ = cam.sample_ray(
        mi.Float(0), u(), mi.Point2f((px + u()) / 1920, (py + u()) / 1080), mi.Point2f(u(), u())
    )
    hits = scene.ray_intersect(ray).shape == mi.ShapePtr(water)
    coverage = np.asarray(hits).reshape(xx.shape + (8,)).mean(-1)
    mask = coverage >= 0.5
    assert not (mask[[0, -1]].any() or mask[:, [0, -1]].any())
    index = (xx + 1920 * yy)[mask]
    if packed is not None:
        index = packed.prepare(index)
    size = len(index)
    ids = mi.UInt32(index)
    a.pilot = time.perf_counter() - start

    def upload(new):
        nonlocal ids
        assert len(new) == size
        ids = mi.UInt32(new)
        dr.eval(ids)

    if packed is not None:
        packed.replace = upload
    elif not gate:
        np.save(folder / f"{a.name}-ids.npy", index)
    print(k, size, a.pilot, flush=True)

    class Packed(mi.Sensor):
        def __init__(self, p):
            super().__init__(p)
            self.m_needs_sample_3 = True

        def sample_ray(self, t, w, uv, ap, active=True):
            coord = uv.x * size
            i = mi.UInt32(dr.minimum(coord, size - 1))
            n = dr.gather(mi.UInt32, ids, i)
            pos = mi.Point2f(
                (mi.Float(n % 1920) + (coord - dr.floor(coord))) / 1920,
                (mi.Float(n // 1920) + uv.y) / 1080,
            )
            return cam.sample_ray(t, w, pos, ap, active)

        def sample_ray_differential(self, *args):
            r, b = self.sample_ray(*args)
            return mi.RayDifferential3f(r), b

        def to_string(self):
            return "Packed133"

    mi.register_sensor("packed" + k, lambda p: Packed(p))
    desc["sensor"] = dict(
        type="packed" + k, film=dict(type="hdrfilm", width=size, height=1, rfilter=dict(type="box"))
    )
    if gate:
        top = desc["liquid130"]
        top["bsdf"] = dict(type="gate132", nested=top["bsdf"])
    s = mi.load_dict(desc)
    base.office_light.prepare_scene(s)
    a.times = []
    return s, a


def run(keys, limit):
    base.flame.register(model="zoned", ch_scale=0.022, bent=True)
    pairs = []
    for k in keys:
        s, a = setup(k)
        _, a.warm = sample(s, a, -1)
        pairs.append((s, a))
    i = 0
    while any(sum(a.times) < limit for s, a in pairs):
        for s, a in pairs[:: (-1) ** i]:
            if sum(a.times) >= limit:
                continue
            x, dt = sample(s, a, i)
            a.times.append(dt)
            np.save(folder / f"{a.name}-{i:03}.npy", x)
            print(a.name, i, round(sum(a.times), 2), x.mean(), flush=True)
        i += 1
    for s, a in pairs:
        (folder / (a.name + ".json")).write_text(json.dumps(vars(a)))


if __name__ == "__main__":
    run(sys.argv[1], float(sys.argv[2]))
