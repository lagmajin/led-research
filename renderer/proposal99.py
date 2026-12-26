"""Explicit proposal masses for the counter camera, after fixture creation."""

import numpy as np
import json


def apply(mi, scene, out):
    params = mi.traverse(scene)
    mass = dict(
        poolWash=0.30,
        strip=0.30,
        globe=0.26,
        pool=0.035,
        bay=0.085,
        tube=0.013,
        nightfill=0.007,
    )
    names = [e.get_shape().id() if e.get_shape() else e.id() for e in scene.emitters()]
    keys = [
        next(
            k
            for k in params.keys()
            if k.startswith(n + ".") and k.endswith(".sampling_weight")
        )
        for n in names
    ]
    w = np.array([params[k] for k in keys], float)
    group = np.array([next(g for g in mass if n.startswith(g)) for n in names])
    for g, target in mass.items():
        mask = group == g
        assert w[mask].sum() > 0
        w[mask] *= target / w[mask].sum()
    for k, v in zip(keys, w):
        params[k] = float(v)
    params.update()
    actual = np.array(scene.pdf_emitter(mi.UInt32(np.arange(len(w), dtype=np.uint32))))
    assert np.allclose(w, actual, atol=2e-6) and actual.min() > 0
    (out / "proposal.json").write_text(
        json.dumps(dict(zip(names, actual.tolist())), indent=2)
    )
