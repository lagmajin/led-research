"""Reuse a single geometry across the day. Never use indoor data to set the exposure."""

from day140 import mi, scene, weather, lab, out, find, loadcsv, root, T
from lightlab import WEIGHTS
import numpy as np


def reference():
    s = mi.load_dict(
        dict(
            type="scene",
            integrator=dict(type="path"),
            env=dict(type="constant", radiance=dict(type="uniform", value=1.0)),
            plane=dict(
                type="disk",
                sensor=dict(
                    type="irradiancemeter",
                    film=dict(type="hdrfilm", width=1, height=1, pixel_format="xyz"),
                ),
            ),
        )
    )
    test = np.array(mi.render(s, spp=524288))[0, 0, 1]
    print("unit radiance", test, "expected", np.pi, flush=True)
    assert abs(test / np.pi - 1) < 0.01


def run(depth, hours, seed=140, spp=262144):
    s = scene(12, depth=depth, meters=True)
    sensors = sorted(s.sensors(), key=lambda o: o.get_shape().id())
    sky = mi.traverse(next(e for e in s.emitters() if e.id() == "sky").nested)
    sun = mi.traverse(next(e for e in s.emitters() if e.id() == "sun"))
    values = []
    for j, h in enumerate(hours):
        diff, beam, w = weather(h)
        sky["radiance.values"] = mi.Float(diff / np.pi)
        sky.update()
        sun["irradiance.values"] = mi.Float(np.maximum(1e-16, beam))
        sun["to_world"] = T.look_at(origin=[0, 0, 0], target=(-w).tolist(), up=[0, 0, 1])
        sun.update()
        a = (
            np.array(
                [
                    np.array(mi.render(s, sensor=sensor, seed=seed + j, spp=spp))[0, 0]
                    for sensor in sensors
                ]
            )
            * WEIGHTS[:, 1].sum()
        )
        if j % 10 == 0:
            print(depth, h, a[:, 1], flush=True)
        values.append(a)
    return np.array(values)


def measured(hours):
    result = []
    weights = WEIGHTS[20:421].copy()
    weights[[0, -1]] *= 0.5
    for seat in range(1, 4):
        lux = loadcsv(find(f"Desk{seat}_Vertical_200305.csv"))
        r = loadcsv(find(f"Desk{seat}_200305.csv"))
        assert np.allclose(hours, r[:, 2]) and np.allclose(hours, lux[:, 2])
        result.append(np.c_[lux[:, 3], r[:, 3:] @ weights])
    return np.stack(result, 1)


if __name__ == "__main__":
    reference()
    hours = np.linspace(8, 18, 101)
    m = measured(hours)
    solar_data = loadcsv(next((root / "Measurements/SkyIrradiance/Processed_csv").glob("DL_NL*csv")))
    rows = solar_data[(solar_data[:, 0] == 3) & (solar_data[:, 1] == 5)]
    assert np.allclose(rows[:, 2:], np.loadtxt(lab / "weather.csv", delimiter=",")[:, :4])
    a = run(18, hours)
    np.savetxt(
        out / "time.csv",
        np.c_[hours, m.reshape(len(hours), -1), a.reshape(len(hours), -1)],
        delimiter=",",
        header="CET,3x[measured lx X Y Z],3x[model X Y Z]",
    )
    test = np.array([8.0, 12.0, 17.0])
    layers = [run(k, test, seed=1140, spp=524288) for k in (3, 6, 12, 18, 30)]
    np.savetxt(
        out / "depth.csv",
        np.c_[[3, 6, 12, 18, 30], np.array(layers)[:, :, :, 1].reshape(5, -1)],
        delimiter=",",
        header="depth,8 12 17 CET each seats 1 2 3 lx",
    )
