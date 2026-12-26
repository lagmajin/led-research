def probe(mi, s, out):
    import drjit as dr
    import numpy as np
    import json

    sensor = s.sensors()[0]
    w, h = map(int, sensor.film().size())
    idx = dr.arange(mi.UInt32, w * h)
    bottles = [x for x in s.shapes() if x.id().startswith("asset1_")]
    posts = [x for x in s.shapes() if x.id().startswith("stripPost")]
    assert len(posts) == 12 and len(bottles) > 0
    counts = []
    pixels = np.zeros(w * h, np.int32)
    for j in range(16):
        pos = mi.Point2f(
            (idx % w + (j % 4 + 0.5) / 4) / w, (idx // w + (j // 4 + 0.5) / 4) / h
        )
        ray, _ = sensor.sample_ray(0, 0.5, pos, mi.Point2f(0.5))
        si = s.ray_intersect(ray)

        def match(ptr, items):
            ok = mi.Bool(False)
            for obj in items:
                ok = ok | (ptr == mi.ShapePtr(obj))
            return ok

        glass = (
            si.is_medium_transition()
            & mi.has_flag(si.bsdf().flags(), mi.BSDFFlags.DeltaReflection)
            & (si.p.y > 4.52)
        )
        sec = s.ray_intersect(
            si.spawn_ray(si.to_world(mi.reflect(si.wi))), active=glass
        )
        hit = glass & match(sec.shape, posts)
        pixels += np.asarray(hit)
        counts.append([int(dr.sum(mi.UInt32(mask))[0]) for mask in (glass, hit)])
    print("probe", np.sum(counts, axis=0), flush=True)
    (out / "glints.json").write_text(
        json.dumps(dict(counts=counts, hist=np.bincount(pixels, minlength=17).tolist()))
    )
    np.save(out / "hits.npy", pixels.reshape(h, w))
