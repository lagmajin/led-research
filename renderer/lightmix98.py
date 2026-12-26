"""Linear group passes. Keep inactive shapes and their BSDFs, zero radiance."""

import numpy as np, json
from guide93 import cached


def isolate(scene, name):
    d = scene.copy()
    for key, item in scene.items():
        if key == "nightfill":
            if name != "outside":
                d[key] = dict(item, scale=0.0)
        elif key.startswith("poolWash"):
            if name != "wash":
                d[key] = dict(item, intensity=0.0)
        elif isinstance(item, dict) and "emitter" in item:
            group = next(
                (g for g in ("globe", "pool", "strip", "tube") if key.startswith(g)),
                "outside",
            )
            if name != group:
                d[key] = dict(item, emitter=dict(item["emitter"], radiance=0.0))
    return d


def run(mi, scene, a):
    scene["sensor"]["film"].update(width=640, height=360)
    images = {}
    names = ["globe", "pool", "strip", "tube", "outside"] + (
        ["wash"] if a.design98 else []
    )
    for name in ["all", *names, "depth2"]:
        cfg = (
            scene
            if name == "all"
            else dict(scene, integrator=dict(scene["integrator"], max_depth=2))
            if name == "depth2"
            else isolate(scene, name)
        )
        s = mi.load_dict(cfg)
        cached(mi, s, a.output)
        img = np.array(mi.render(s, spp=32, seed=180001))
        assert np.isfinite(img).all()
        images[name] = img
        np.save(a.output / (name + ".npy"), img)
        print(name, img.mean(), flush=True)
        del s
    print(
        "combined difference", abs(sum(images[k] for k in names) - images["all"]).max()
    )
