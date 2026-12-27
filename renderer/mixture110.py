"""Assumed mixed sources with real relative sodium and LED spectra."""

import numpy as np
from copy import deepcopy
import sodium108

# Same night HDRI in both scenarios. Scale is an artistic, uncalibrated assumption.
ENV_SCALE = 0.00015
LED_HEALTH = {
    "fresh": 1.0,
    "clean200a": 13194.0 / 16399.0,
    "dirty200a": 11341.0 / 16399.0,
}
SOX_HEALTH = {"new": 1.0, "nominal5000": 0.90}


def apply(scene, scenario, health="fresh", sox="new"):
    if health not in LED_HEALTH or sox not in SOX_HEALTH:
        raise ValueError("unknown fixture state")
    if scenario != "mixed" and (health != "fresh" or sox != "new"):
        raise ValueError("health cases require mixed scenario")
    scene["nightfill"]["scale"] = ENV_SCALE
    if scenario == "environment":
        for n in (0, 1):
            scene[f"face108_{n}"].pop("emitter")
    elif scenario == "mixed":
        cmf = np.loadtxt(
            sodium108.ROOT.parent / "experiments/neon/74-neon/CIE_xyz_1931_2deg.csv",
            delimiter=",",
        )
        source = np.loadtxt(sodium108.ROOT / "local-data/acuvivid.csv", delimiter=",")
        w = np.arange(380.0, 781.0)
        sp = np.interp(w, source[:, 0], source[:, 1], left=0, right=0)
        y = np.interp(w, cmf[:, 0], cmf[:, 2])
        val = 683 * np.trapezoid(sp * y, w)
        scale = sodium108.LUMENS / (sodium108.AREA * sodium108.angular_integral() * val)
        nested = scene["face108_1"]["emitter"]["nested_emitter"]
        nested["radiance"] = deepcopy(nested["radiance"])
        rad = nested["radiance"]
        assert rad is not scene["face108_0"]["emitter"]["nested_emitter"]["radiance"]
        rad["values"] = ", ".join(map(str, sp * scale * LED_HEALTH[health]))
        sodium = scene["face108_0"]["emitter"]["nested_emitter"]["radiance"]
        lps = np.fromstring(sodium["values"], sep=",")
        sodium["values"] = ", ".join(map(str, lps * SOX_HEALTH[sox]))
        assert (
            rad["values"]
            != scene["face108_0"]["emitter"]["nested_emitter"]["radiance"]["values"]
        )
        print(
            "LED state",
            health,
            "flux ratio",
            LED_HEALTH[health],
            "SOX state",
            sox,
            "flux ratio",
            SOX_HEALTH[sox],
            flush=True,
        )
        print(
            "mixed: sodium face0, AcuVivid measured LED SPD face1, 8575 lm each before state multipliers, same approximate GR100 distribution",
            flush=True,
        )
    else:
        raise ValueError(scenario)
    print("night HDR assumed scale", ENV_SCALE, flush=True)


def probe(scene, path, width, height):
    import mitsuba as mi, drjit as dr

    idx = dr.arange(mi.UInt32, width * height)
    ray, _ = scene.sensors()[0].sample_ray(
        0,
        0.5,
        mi.Point2f((idx % width + 0.5) / width, (idx // width + 0.5) / height),
        mi.Point2f(0.5),
    )
    si = scene.ray_intersect(ray)
    shapes = {s.id(): s for s in scene.shapes()}
    for name in (
        "water",
        "panel108_0",
        "panel108_1",
        "panel108_2",
        "face108_0",
        "face108_1",
    ):
        if name not in shapes:
            raise ValueError("missing shape " + name)
        mask = np.array(si.shape == mi.ShapePtr(shapes[name])).reshape(height, width)
        print(name, "primary pixels", int(mask.sum()), flush=True)
        np.save(path / (name + ".npy"), mask)
    sky = np.array(~si.is_valid()).reshape(height, width)
    print("sky primary pixels", int(sky.sum()), flush=True)
    np.save(path / "sky.npy", sky)
