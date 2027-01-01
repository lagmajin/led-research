"""Angle-dependent transmission and measured skies, DL_NL."""

import numpy as np
import day140 as d
from day140 import mi, dr, nm, find, root, solar, atmosphere
from lightlab import WEIGHTS

out = d.ROOT / "renderer/output141"
out.mkdir(exist_ok=True)


class Absorption(mi.Texture):
    def __init__(self, props):
        super().__init__(props)
        self.base = props["base"]

    def eval(self, si, active=True):
        # Beer path length in glass, with incoherent surface reflection handled by thindielectric.
        mu2 = dr.square(si.wi.z)
        return self.base.eval(si, active) ** dr.rsqrt(1 - (1 - mu2) / (1.52**2))

    def mean(self):
        return self.base.mean()

    def to_string(self):
        return "AngleAbsorption"


mi.register_texture("angle_absorption", lambda props: Absorption(props))


def modify(obj, angular=True, trees=True, buildings=True):
    if angular:
        for pane in ["pane0", "pane1"]:
            bsdf = obj[pane]["bsdf"]
            bsdf["specular_transmittance"] = dict(
                type="angle_absorption", base=bsdf["specular_transmittance"]
            )
    if not trees:
        obj.pop("Trees")
    if not buildings:
        obj.pop("NeighboringBuilding")


def data(day, h):
    w = solar(h, date=f"2020-03-{day:02}")
    weather = d.loadcsv(next((root / "Measurements/SkyIrradiance/Processed_csv").glob("DL_NL*csv")))
    row = weather[(weather[:, 0] == 3) & (weather[:, 1] == day) & np.isclose(weather[:, 2], h)][0]
    a = d.loadcsv(find(f"Sky_2003{day:02}.csv"))
    s = a[np.isclose(a[:, 2], h)][0, 3:]
    assert np.all(np.isfinite(s)) and s.max() > 0
    b, _ = atmosphere(nm, w[2], 0)
    return s / np.trapezoid(s, nm) * row[4] * 0.46, b / np.trapezoid(b, nm) * max(0, row[5]) * 0.42, w


def split(diffuse, beam, w):
    # Preserve the global horizontal SPD shape and the separate visible energies.
    D = np.trapezoid(diffuse)
    B = np.trapezoid(beam) * w[2]
    if B <= 0:
        return diffuse, beam
    total = diffuse * (D + B) / D
    sun, sky = atmosphere(nm, w[2], 0)
    odds = sun / sky
    lo, hi = 0.0, 1e7
    for _ in range(55):
        c = (lo + hi) / 2
        if np.trapezoid(total / (1 + c * odds)) > D:
            lo = c
        else:
            hi = c
    diffuse = total / (1 + c * odds)
    direct = (total - diffuse) / w[2]
    assert np.isclose(np.trapezoid(diffuse), D) and np.allclose(total, diffuse + w[2] * direct)
    return diffuse, direct


def meter(sc, spp=262144, seed=141):
    return (
        np.array(
            [
                np.asarray(mi.render(sc, sensor=sensor, spp=spp, seed=seed))[0, 0]
                for sensor in sorted(sc.sensors(), key=lambda s: s.get_shape().id())
            ]
        )
        * WEIGHTS[:, 1].sum()
    )


import cv2
from office_directional_window import register

cases = [(5, 9), (5, 12), (5, 15), (5, 16), (12, 9), (12, 12), (12, 14), (12, 15), (12, 16)]
N = 128
M = 360


def sky(day, h, rotation=-69, mask=8, *, exclude=None, center=(468,350), radius_px=360, horizon="median", acceptance_model=None, month=3):
    def time_delta(f):
        a, b, c = map(int, f.name.split("_")[4].split(".")[0].split("-"))
        return abs(a * 3600 + b * 60 + c - h * 3600)

    file = min(root.rglob(f"DL_NL_Sky_20{month:02}{day:02}*.hdr"), key=time_delta)
    assert time_delta(file) <= 5
    raw = cv2.imread(str(file), -1) @ np.array([0.0722, 0.7152, 0.2126])
    assert raw.shape == (676, 901)
    mu = (np.arange(N)[:, None] + 0.5) / N
    phi = (np.arange(M)[None, :] + 0.5) * 2 * np.pi / M
    radius = radius_px * np.sqrt(1 - mu)
    angle = phi + np.radians(rotation)
    x = center[0] + radius * np.cos(angle)
    y = center[1] + radius * np.sin(angle)
    grid = cv2.remap(raw, x.astype("f"), y.astype("f"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    s = solar(h, date=f"2020-{month:02}-{day:02}")
    t = np.sqrt(1 - mu**2)
    cosine = t * (np.cos(phi) * s[0] + np.sin(phi) * s[1]) + mu * s[2]
    valid = grid > 0
    if exclude is None:
        exclude = day == 12 and h in (9,12,14)
    if exclude and acceptance_model is None:
        valid &= cosine < np.cos(np.radians(mask))
    # Replace missing horizon and solar cap by the median at that elevation.
    bins = np.nanmedian(np.where(valid, grid, np.nan), axis=1)
    if horizon == "upper":
        # Walk up the same azimuth, skipping masked circumsolar samples.
        z = np.arange(N)[:, None]
        upper = np.minimum.accumulate(np.where(valid, z, N)[::-1], axis=0)[::-1]
        use = (grid <= 0) & (mu < .25) & (upper < N)
        if exclude and acceptance_model is None:
            use &= cosine < np.cos(np.radians(mask))
        neighbor = np.take_along_axis(grid, np.minimum(upper, N-1), axis=0)
        grid = np.where(use, neighbor, grid)
        valid |= use
    elif horizon != "median":
        raise ValueError("horizon must be median or upper")
    grid = np.where(valid, grid, bins[:, None])
    if exclude and acceptance_model is not None:
        # Split first, then restore the measured diffuse horizontal level.
        response = acceptance_model(np.arccos(np.clip(cosine, -1, 1)))
        if not np.all((response >= 0) & (response <= 1)):
            raise ValueError("invalid angular response")
        grid *= 1 - response
    grid /= 2 * np.mean(grid * mu)
    assert np.isfinite(grid).all()
    return grid


class Sky:
    def __init__(self):
        self.values = mi.Float([1.0] * (N * M))

    def __call__(self, w):
        z = dr.clip(w.z, 0.0, 1.0)
        i = mi.UInt32(dr.minimum(N - 1, z * N))
        angle = dr.atan2(w.y, w.x) / (2 * np.pi)
        j = mi.UInt32(dr.minimum(M - 1, (angle - dr.floor(angle)) * M))
        return dr.select(w.z > 0, dr.gather(mi.Float, self.values, i * M + j), 0.0)


def prepare(tag, meters=True, *, inputs=data, sky_map=None, customize=None):
    dist = Sky()
    plugin = "sky141_" + tag + str(int(meters))
    register(mi, dist, plugin, asymmetric=True)

    def setup(obj):
        modify(
            obj,
            angular=tag not in ("base", "hdr"),
            trees=tag != "noTrees",
            buildings=tag != "noBuildings",
        )

        if customize is not None:
            customize(obj)
        if tag != "base":
            obj["sky"]["type"] = plugin

    sc = d.scene(12, meters=meters, modify=setup)
    sk = mi.traverse(next(e for e in sc.emitters() if e.id() == "sky").nested)
    sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))

    def update(day, h, gain=1.0):
        diffuse, beam, w = inputs(day, h)
        if tag in ("split", "splitGain"):
            diffuse, beam = split(diffuse, beam, w)
        if tag != "base":
            dist.values = mi.Float((sky if sky_map is None else sky_map)(day, h).astype("f").ravel())
        sk["radiance.values"] = mi.Float(diffuse * gain / np.pi)
        sk.update()
        sun["irradiance.values"] = mi.Float(np.maximum(1e-16, beam))
        sun["to_world"] = d.T.look_at(origin=[0, 0, 0], target=(-w).tolist(), up=[0, 0, 1])
        sun.update()

    return sc, update


def observed(day, h):
    vals = []
    W = WEIGHTS[20:421].copy()
    W[[0, -1]] *= 0.5
    for i in (1, 2, 3):

        def at(k):
            a = d.loadcsv(find(f"Desk{i}{k}_2003{day:02}.csv"))
            return a[np.isclose(a[:, 2], h)][0, 3:]

        vals.append([at("_Vertical")[0], *(at("") @ W)])
    return np.array(vals)


def run():
    rows = []
    for ix, tag in enumerate(
        ["base", "hdr", "angle", "noTrees", "noBuildings", "calibrated", "split", "splitGain"]
    ):
        sc, update = prepare(tag)
        if tag in ("calibrated", "splitGain"):
            train = np.asarray(rows)
            sub = train[
                (train[:, 0] == (2 if ix == 5 else 6)) & (train[:, 1] == 5) & (train[:, 2] <= 12)
            ]
            gain = sub[:, 4].sum() / sub[:, 9].sum()
            print("gain", gain, flush=True)
        else:
            gain = 1.0
        for day, h in cases:
            update(day, h, gain)
            measured = observed(day, h)
            pred = meter(sc, 524288)
            print(tag, day, h, pred[:, 1].round(1), flush=True)
            for i in range(3):
                rows.append([ix, day, h, i + 1, *measured[i], *pred[i], gain])
        np.savetxt(
            out / "audit.csv",
            rows,
            delimiter=",",
            fmt="%.10g",
            header="mode,day,hour,seat,measured_lx,X,Y,Z,sim_X,sim_Y,sim_Z,sky_gain",
        )
        del sc, update


if __name__ == "__main__":
    run()
