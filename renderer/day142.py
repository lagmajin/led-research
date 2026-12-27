"""Outdoor-only daylight comparison. No interior readings in inputs()."""

import numpy as np
import day141 as prev
from lightlab import WEIGHTS

out = prev.d.ROOT / "renderer/output142"
out.mkdir(exist_ok=True)
cases = [(7, i) for i in range(10, 17)] + prev.cases
modes = ["angle", "split", "perez", "crown", "hdr", "noTrees", "noBuildings", "mask"]
W = WEIGHTS[20:421, 1].copy()
W[[0, -1]] *= 0.5


def record(kind, day, h):
    a = prev.d.loadcsv(next((prev.root / "Measurements" / kind / "Processed_csv").glob("DL_NL*csv")))
    return a[(a[:, 0] == 3) & (a[:, 1] == day) & np.isclose(a[:, 2], h)][0, 3:]


def perez(mu, D, B, dew):
    # Perez et al. (1990) luminous efficacy, zenith in radians.
    z = np.arccos(mu)
    am = 1 / (mu + 0.50572 * (96.07995 - np.degrees(z)) ** -1.6364)
    delta = D * am / 1360
    epsilon = 1 + B / D / (1 + 1.041 * z**3)
    k = np.searchsorted([1.065, 1.23, 1.5, 1.95, 2.8, 4.5, 6.2], epsilon, side="right")
    water = np.exp(0.08 * dew - 0.075)
    direct = np.array(
        [
            [57.2, -4.55, -2.98, 117.12],
            [98.99, -3.46, -1.21, 12.38],
            [109.83, -4.9, -1.71, -8.81],
            [110.34, -5.84, -1.99, -4.56],
            [106.36, -3.97, -1.75, -6.16],
            [107.19, -1.25, -1.51, -26.73],
            [105.75, 0.77, -1.26, -34.44],
            [101.18, 1.58, -1.10, -8.29],
        ]
    )
    diffuse = np.array(
        [
            [97.24, -0.46, 12, -8.91],
            [107.22, 1.15, 0.59, -3.95],
            [104.97, 2.96, -5.52, -8.77],
            [102.39, 5.59, -13.95, -13.9],
            [100.71, 5.94, -22.75, -23.74],
            [106.42, 3.83, -36.15, -28.83],
            [141.88, 1.90, -53.24, -14.03],
            [152.23, 0.35, -45.27, -7.98],
        ]
    )
    return D * (diffuse[k] @ [1, water, mu, np.log(delta)]), max(
        0, B * (direct[k] @ [1, water, np.exp(5.73 * z - 5), delta])
    )


def inputs(day, h):
    diff, beam, w = prev.data(day, h)
    _, D, B = record("SkyIrradiance", day, h)
    dew = record("DewPointTemperature", day, h)[0]
    sky, sun = perez(w[2], D, max(0, B), dew)
    diff, beam = prev.split(diff, beam, w)
    return diff * (sky / (W @ diff)), beam * (sun / max(1e-15, W @ beam)), w


def prepare(mode, meters=True):
    def maps(day, h):
        exclude = record("SkyIrradiance", day, h)[2] > 100
        if mode == "mask" and day == 7:
            exclude = True
        return prev.sky(day, h, exclude=exclude)

    def adjust(obj):
        if mode == "crown":
            obj["Trees"]["bsdf"]["opacity"] = 1 - np.sqrt(0.67).item()

    return prev.prepare(
        mode,
        meters,
        inputs=prev.data if mode in ("angle", "split") else inputs,
        sky_map=maps,
        customize=adjust,
    )


def run():
    rows = []
    for i, mode in enumerate(modes):
        sc, update = prepare(mode)
        for day, h in cases:
            update(day, h)
            value = prev.meter(sc, spp=262144, seed=142)
            obs = prev.observed(day, h)
            for j in range(3):
                rows.append([i, day, h, j + 1, *obs[j], *value[j]])
        del sc, update
        np.savetxt(
            out / "audit.csv",
            rows,
            delimiter=",",
            fmt="%.9g",
            header="mode,day,hour,seat,lux,mX,mY,mZ,pX,pY,pZ",
        )
        print(mode, flush=True)


if __name__ == "__main__":
    run()
