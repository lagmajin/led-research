"""Forward photon counts on finite coaxial receivers, including exit positions."""

import numpy as np
import halogen119_trace as tr
from lightlab import WEIGHTS, NM


def run():
    tr.mi.set_variant("cuda_ad_spectral")
    out = tr.ROOT / "output138"
    out.mkdir(exist_ok=True)
    phot = tr.h.gamma_chart_spectrum(NM) * WEIGHTS[:, 1] * ((NM >= 390) & (NM <= 770))
    rho = tr.h.nist_al_reflectance(NM)
    weights = np.array([phot @ rho**i / phot.sum() for i in range(513)])
    rows = []
    for glass in [False, True]:
        scene = tr.build_scene(out, 24, 5, 0.0065, True, glass)
        for seed in range(13801, 13805):
            n = 250000
            p, d = tr.previous.sample_rays(n, seed, 5)
            rays, m, g, left, xy = tr.trace_chunk(*scene, p, d, seed + 10000, 512, with_exit=True)
            print(seed, left, np.isfinite(xy).mean(), len(xy))
            assert np.all(np.isfinite(xy)) and left < 250
            slope = rays[:, :2] / -rays[:, 2:]
            rng = np.random.default_rng(seed + 70000)
            phase = rng.uniform(0, 2 * np.pi, len(xy))
            uniform = (
                0.021 * np.sqrt(rng.random((len(xy), 1))) * np.stack([np.cos(phase), np.sin(phase)], -1)
            )
            shuffled = xy.copy()
            for depth in np.unique(m):
                idx = np.flatnonzero(m == depth)
                shuffled[idx] = xy[rng.permutation(idx)]
            for reflect in [False, True]:
                w = 234.924636 / n * weights[m] * (True if reflect else m == 0)
                row = [
                    int(glass),
                    int(reflect),
                    seed,
                    left,
                    w.sum(),
                    w[np.linalg.norm(slope, axis=1) < np.tan(np.deg2rad(10))].sum(),
                ]
                for points in [xy, uniform, shuffled]:
                    for h in [0.05, 0.1, 0.3, 1.0, 3.0]:
                        r = h * np.tan(np.deg2rad(5))
                        row.append(
                            w[np.linalg.norm(points + h * slope, axis=1) < r].sum() / (np.pi * r * r)
                        )
                rows.append(row)
    np.savetxt(
        out / "gpu.csv",
        rows,
        delimiter=",",
        header="glass,mirror,seed,remaining,lm,lm10,lux05,lux10,lux30,lux100,lux300,uniform05,uniform10,uniform30,uniform100,uniform300,shuffle05,shuffle10,shuffle30,shuffle100,shuffle300",
    )
    print(np.array(rows).reshape(2, 4, 2, -1).mean(1))


if __name__ == "__main__":
    run()
