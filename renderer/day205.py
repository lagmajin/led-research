import os
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from day170 import setup, change, configure, m, d, np, old, mi, n, uv, L, exp as prior
import day169_render

out = prior.parent / "188-series"

from day141 import solar

archive = np.loadtxt(out / "archive.csv", delimiter=",")
split = __name__ == "__main__" and "--split-regions" in sys.argv
half = __name__ == "__main__" and "--half-depth" in sys.argv
event_only = __name__ == "__main__" and "--event" in sys.argv
blend = __name__ == "__main__" and "--blend" in sys.argv
neighbors = blend or event_only or __name__ == "__main__" and "--neighbors" in sys.argv
angular = neighbors or __name__ == "__main__" and "--angular" in sys.argv
sync = __name__ == "__main__" and "--sync" in sys.argv
adaptive = __name__ == "__main__" and "--adaptive" in sys.argv
motion = adaptive or __name__ == "__main__" and "--motion" in sys.argv
reflected = __name__ == "__main__" and "--reflected" in sys.argv
feb_direct = __name__ == "__main__" and "--feb-direct" in sys.argv
feb = feb_direct or __name__ == "__main__" and "--feb" in sys.argv
diagnose = feb_direct and os.getenv("DL_HOLDOUT") == "26"
upper = __name__ == "__main__" and "--upper" in sys.argv
if blend and not upper:
    raise ValueError("--blend requires --upper")
if upper and (event_only or sync or reflected or motion or (angular and not neighbors)):
    raise ValueError("--upper combines only with --neighbors or --blend")
if upper or feb:
    pane_top = np.loadtxt(out.parent / "203-footprint/geometry.csv", delimiter=",")[
        2:, 2
    ].max()
forward = (
    feb
    or upper
    or reflected
    or motion
    or angular
    or sync
    or __name__ == "__main__"
    and "--forward" in sys.argv
)
if blend and not upper:
    raise ValueError("--blend requires --upper")
if upper and (event_only or sync or reflected or motion or (angular and not neighbors)):
    raise ValueError("--upper combines only with --neighbors")
if sum((half, split, forward)) > 1 or sum((angular, sync, motion, reflected)) > 1:
    raise ValueError("choose one experiment")
out = out.parent / (
    ("218-transfer" if os.getenv("DL_HOLDOUT") == "218" else "217-feb")
    if feb
    else "216-hdr"
    if upper or (neighbors and not event_only)
    else "215-reflected"
    if reflected
    else "212-motion"
    if motion
    else "211-neighbors"
    if neighbors
    else "210-angular"
    if angular
    else "209-sync"
    if sync
    else "208-days"
    if forward
    else "207-half"
    if half
    else "206-split"
    if split
    else "205-depth"
)
keys = []
for day, t, dni, *_ in archive:
    if 810 <= t <= 1014 and dni > 300:
        keys.append(
            [len(keys), day, t / 60, *solar(t / 60, date=f"2020-03-{int(day):02}")]
        )
if feb:
    from day217_fetch import times, series, root

    if any(
        v.startswith("--") and v not in ("--feb", "--feb-direct") for v in sys.argv[1:]
    ):
        raise ValueError("use --feb alone")
    keys = [
        [i, day, t / 60, *solar(t / 60, date=f"2020-02-{day:02}")]
        for i, (day, t) in enumerate(times)
    ]
    spa_path = out / "spa.csv"
    spa = np.loadtxt(spa_path, delimiter=",") if spa_path.exists() else None
    if not feb_direct and spa is None:
        raise ValueError("run day217_spa.py first")
    if spa is not None:
        assert np.allclose(spa[:, :2], np.array(keys)[:, 1:3])
    if not diagnose:
        np.savetxt(out / "directions.csv", np.array(keys)[:, 1:], delimiter=",")
    dew_table = series("DewPointTemperature")
    irradiance = series("SkyIrradiance")
    raw = {
        r[:16]: list(map(float, r.split(",")[1:3]))
        for r in next(
            root.glob("Data/Measurements/SkyIrradiance/Raw_csv-txt/DL_NL*.csv")
        )
        .read_text()
        .splitlines()[1:]
    }
    weather = []
    for idx, day, h, *w in keys:

        def record_feb(table):
            return table[
                (table[:, 0] == 2) & (table[:, 1] == day) & np.isclose(table[:, 2], h)
            ][0, 3:]

        dew = record_feb(dew_table)[0]
        _, D0, B0 = record_feb(irradiance)
        dt = round(h * 60) + 1
        B1, D1 = raw[f"{day:02}/02/2020 {dt // 60:02}:{dt % 60:02}"]
        weather.append(
            [
                day,
                h,
                D0,
                B0,
                D1,
                B1,
                *old.perez(w[2], D0, B0, dew),
                *old.perez(w[2], D1, max(B1, 0), dew),
            ]
        )
    if not diagnose:
        np.savetxt(out / "weather.csv", weather, delimiter=",")
if event_only:
    keys = [row for row in keys if row[1:3] == [13, 16.8]]
if blend:
    keys = [
        row
        for row in keys
        if (row[1], round(row[2] * 60))
        in [(13, 1008), (17, 948), (17, 954), (17, 960), (17, 972)]
    ]
    assert len(keys) == 5
if neighbors:
    from day140_fetch import root, extract, json, concurrent

    needed = {(day, round(h * 60) + dt) for _, day, h, *_ in keys for dt in [-6, 6]}
    files = {}
    for name, meta in json.loads((root / "index.json").read_text()).items():
        if "/DL_NL_Sky_2003" not in name or not name.endswith(".hdr"):
            continue
        fields = name.split("/")[-1].split("_")
        hour, minute, second = map(int, fields[4][:8].split("-"))
        stamp = (int(fields[3][-2:]), round(hour * 60 + minute + second / 60))
        if stamp in needed:
            files[stamp] = (name, meta)
    assert files.keys() == needed
    if not (event_only or blend):
        timestamps = []
        for idx, day, h, *_ in keys:
            for delta in [-6, 6]:
                stamp = round(h * 60) + delta
                name, meta = files[day, stamp]
                hh, mm, ss = map(int, name.split("/")[-1].split("_")[4][:8].split("-"))
                skew = hh * 3600 + mm * 60 + ss - stamp * 60
                assert abs(skew) <= 5
                timestamps.append(
                    [idx, day, stamp, delta, skew, int("XXX" in name), meta[3]]
                )
        np.savetxt(out / "frames.csv", timestamps, delimiter=",", fmt="%d")
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(extract, files.values()))
from inspect import getclosurevars
from day143 import patches

oldm = np.loadtxt(out.parent / "184-track/meter.csv", delimiter=",")
shift = np.median(oldm[:, 3:5], axis=0)
center = [468, 350] + shift
bands = patches()
from tempfile import TemporaryDirectory
from pathlib import Path


import drjit as dr

a = np.loadtxt(out.parent / "190-yaw/d0.csv", delimiter=",").reshape(-1, 3, 4)
b = np.loadtxt(out.parent / "190-yaw/b0.csv", delimiter=",").reshape(-1, 2, 8)
fresh = np.loadtxt(out.parent / "199-seats/background.csv", delimiter=",").reshape(
    -1, 3, 2, 6
)
hits = np.loadtxt(out.parent / "203-footprint/hits.csv", delimiter=",").reshape(
    -1, 2, 2, 9
)
t = np.loadtxt(out.parent / "146-limb/timing.csv", delimiter=",")
sel = hits[:, 0, 0, 0].astype(int)
date = a[sel, 0, 0]
Y = np.array(
    [
        t[(t[:, 0] == d0) & (t[:, 1] == round(h * 60)), 4:6].reshape(2)
        for d0, h in a[sel, 0, :2]
    ]
)
bg = np.concatenate([b[sel, :, 5:7], fresh[sel, 0, :, 3:5]], 1).mean(1)
tau = (Y - bg) / (hits[:, :, 0, 2] * b[sel, 0, 4, None])
eta = 1.52
r0 = ((eta - 1) / (eta + 1)) ** 2
f0 = (1 - r0) / (1 + r0)


def regional(self, si, active=True):
    path = dr.rsqrt(1 - (1 - dr.square(si.wi.z)) / eta**2)
    scale = dr.select(si.p.y + si.p.z < 7, float(scales[0]), float(scales[1]))
    depth = dr.select(inside(si.p.y, si.p.z), scale, 1.0)
    return self.base.eval(si, active) ** (path * depth)


def inside(y, z):
    result = False
    for j in range(2):
        result = result | (
            (y >= lo[j, 0]) & (y <= hi[j, 0]) & (z >= lo[j, 1]) & (z <= hi[j, 1])
        )
    return result


old.prev.Absorption.eval = regional
T = m.trans(1.0) / f0**2
assert np.all((T > 0) & (T < 1))
W = old.W / old.W.sum()
if not diagnose:
    np.savetxt(out / "spectrum.csv", np.c_[d.nm, W, T], delimiter=",")


def fit(target):
    low, high = np.zeros(2), np.full(2, 64.0)
    for _ in range(48):
        mid = (low + high) / 2
        adjust = f0**2 * (T ** mid[:, None] @ W) > target
        low = np.where(adjust, mid, low)
        high = np.where(adjust, high, mid)
    return high


if sync:
    from day140_fetch import root

    raw = {
        r[:16]: list(map(float, r.split(",")[1:3]))
        for r in next(
            root.glob("Data/Measurements/SkyIrradiance/Raw_csv-txt/DL_NL*.csv")
        )
        .read_text()
        .splitlines()[1:]
    }
    weather = []
    for i, day, h, *w in keys:
        dew = old.record("DewPointTemperature", int(day), h)[0]
        for dt in range(-4, 5):
            t = round(h * 60) + dt
            B, D = raw[f"{int(day):02}/03/2020 {t // 60:02}:{t % 60:02}"]
            weather.append([i, dt, B, D, *old.perez(w[2], D, max(0, B), dew)])
    np.savetxt(out / "weather.csv", weather, delimiter=",")
for key in (
    [5]
    if diagnose
    else [1, 2, 3, 4]
    if feb and not feb_direct and out.name == "218-transfer"
    else ([0, 1, 2, 3, 4] if spa is not None else [0, 1, 2])
    if feb
    else [100, 101]
    if upper and not neighbors
    else [100]
    if reflected or angular or sync or motion
    else [0, 50, 100]
    if forward
    else ["mid", "sky0", "sky50", "sky100"]
    if half
    else [1, 2, 0]
    if split
    else [0, -50, 50]
):
    sky_only = (upper and key == 101) or angular or sync or half and key != "mid"
    margin = 50 if split or half or forward else key
    for meters in (
        [False]
        if motion or feb_direct or (feb and key == 4)
        else [True]
        if sky_only or reflected
        else [False, True]
    ):
        sc, u = setup(0.08, meters)
        with TemporaryDirectory() as temp:
            day169_render.exp = Path(temp)
            change(sc, 0)
        if meters:
            configure(sc, [0] * 3)
            sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
        else:
            u(16, 9)
        rows = []

        def samples():
            for row in keys:
                if not motion:
                    yield row, 0
                elif not adaptive:
                    for delta in sorted([*range(-60, 61, 5), 1]):
                        yield row, delta
                else:
                    for delta in range(-60, 61, 30):
                        yield row, delta
                    vis = np.asarray(rows[-15:])[:, 3].reshape(5, 3)
                    if np.any((vis > 0) & (vis < 1)) or np.any(np.ptp(vis, axis=0) > 0):
                        for delta in range(-60, 61, 5):
                            if delta % 30:
                                yield row, delta

        for row, dt in samples():
            idx, day, h = int(row[0]), int(row[1]), row[2]
            w = np.array(row[3:6])
            training = date <= 12 if forward else date != day
            target = np.median(tau[training], axis=0)

            lo = hits[training, :, :, 5:7].min((0, 2))
            hi = hits[training, :, :, 7:9].max((0, 2))
            lo -= margin / 1000
            hi += margin / 1000
            if upper or (feb and key in [1, 3, 4, 5]):
                hi[1, 1] = pane_top
            scales = fit(target)
            if split:
                scales[(np.array([1, 2]) & key) == 0] = 1
            if feb and key == 2:
                scales[:] = 1
            if forward and not upper and not feb:
                scales[1] = 1 + key / 100 * (scales[1] - 1)
            if half:
                fraction = int(key[3:]) / 100 if sky_only else 0.5
                scales[1] = 1 + fraction * (scales[1] - 1)
            sp, diff = d.atmosphere(d.nm, w[2], 0)
            if feb:
                sky_lux, beam = weather[idx][6:8]
                if key in (3, 4):
                    # Isolate the effect of changing the solar direction.
                    w = spa[idx, 2:5]
            else:
                _, D, B = old.record("SkyIrradiance", day, h)
                sky_lux, beam = old.perez(
                    w[2], D, max(B, 0), old.record("DewPointTemperature", day, h)[0]
                )
            if sky_only:
                beam = 0.0
            if meters:
                base = old.prev.sky(
                    day, h, exclude=True, center=tuple(center), month=2 if feb else 3
                )
                sun["to_world"] = d.T.look_at(
                    origin=[0, 0, 0], target=(-w).tolist(), up=[0, 0, 1]
                )
                sun["irradiance.values"] = mi.Float(
                    np.maximum(1e-16, sp * beam / (old.W @ sp))
                )
                sun.update()
                mode = 0
                grid = base
                getclosurevars(u).nonlocals["color"].set(grid, diff, bands)
                sky = mi.traverse(
                    next(e for e in sc.emitters() if e.id() == "sky").nested
                )
                sky["radiance.values"] = mi.Float(
                    diff * sky_lux / (np.pi * (old.W @ diff))
                )
                sky.update()
                if feb:
                    color = getclosurevars(u).nonlocals["color"]
                    for mode in range(3):
                        if mode == 1:
                            sun["irradiance.values"] = mi.Float(np.full_like(sp, 1e-16))
                            sun.update()
                        if mode == 2:
                            later = old.prev.sky(
                                day,
                                h + 0.1,
                                exclude=True,
                                center=tuple(center),
                                month=2,
                            )
                            color.values = mi.Float(later.astype("f").ravel())
                        for seed in [187, 188]:
                            rows.append(
                                [
                                    idx,
                                    mode,
                                    seed,
                                    *old.prev.meter(sc, 65536, seed)[:, 1],
                                ]
                            )
                    continue
                if reflected:
                    for offset in [-60, 0, 50, 60]:
                        direction = np.asarray(
                            solar(h + offset / 3600, date=f"2020-03-{day:02}")
                        )
                        sun["to_world"] = d.T.look_at(
                            origin=[0, 0, 0], target=(-direction).tolist(), up=[0, 0, 1]
                        )
                        sun.update()
                        for seed in [187, 188]:
                            rows.append(
                                [
                                    idx,
                                    offset,
                                    seed,
                                    sky_lux,
                                    beam,
                                    *old.prev.meter(sc, 65536, seed)[:, 1],
                                ]
                            )
                    continue
                if blend:
                    color = getclosurevars(u).nonlocals["color"]
                    maps = [
                        old.prev.sky(
                            day, h + dt0 / 60, exclude=True, center=tuple(center)
                        )
                        for dt0 in [-6, 6]
                    ]
                    weight = 0.8347161483682816 / 6  # Experiment 209
                    for mix in [0, 0.5, 1]:
                        layer = (1 - weight) * base + weight * (
                            (1 - mix) * maps[0] + mix * maps[1]
                        )
                        color.values = mi.Float(layer.astype("f").ravel())
                        for seed in [187, 188]:
                            rows.append(
                                [idx, mix, seed, *old.prev.meter(sc, 65536, seed)[:, 1]]
                            )
                    continue
                if neighbors:
                    color = getclosurevars(u).nonlocals["color"]
                    event = day == 13 and h == 16.8
                    saved = scales.copy()
                    for delta in [-6, 0, 6] if event else [-6, 6]:
                        grid = (
                            base
                            if not delta
                            else old.prev.sky(
                                day, h + delta / 60, exclude=True, center=tuple(center)
                            )
                        )
                        mu = (np.arange(len(grid))[:, None] + 0.5) / len(grid)
                        phi = (
                            (np.arange(grid.shape[1])[None, :] + 0.5)
                            * 2
                            * np.pi
                            / grid.shape[1]
                        )
                        dot = mu * w[2] + np.sqrt(1 - mu**2) * (
                            np.cos(phi) * w[0] + np.sin(phi) * w[1]
                        )
                        ring = (dot >= np.cos(np.deg2rad(20))) & (
                            dot < np.cos(np.deg2rad(8))
                        )
                        for adjusted in [1, 0] if event else [1]:
                            scales = saved if adjusted else np.ones(2)
                            for mask in [0, 1] if event else [0]:
                                layer = grid * ring if mask else grid
                                color.values = mi.Float(layer.astype("f").ravel())
                                for seed in range(187, 203 if event else 189):
                                    rows.append(
                                        [
                                            idx,
                                            delta,
                                            adjusted,
                                            mask,
                                            seed,
                                            2 * np.mean(layer * mu),
                                            *old.prev.meter(sc, 65536, seed)[:, 1],
                                        ]
                                    )
                    continue
                if angular:
                    color = getclosurevars(u).nonlocals["color"]
                    for mode in (
                        [-2, -1, *range(10)] if day == 13 and h == 16.8 else [-2]
                    ):
                        grid = base
                        if mode == -2:
                            grid = old.prev.sky(
                                day, h, exclude=True, mask=2.5, center=tuple(center)
                            )
                        mu = (np.arange(len(grid))[:, None] + 0.5) / len(grid)
                        if mode >= 0:
                            phi = (
                                (np.arange(grid.shape[1])[None, :] + 0.5)
                                * 2
                                * np.pi
                                / grid.shape[1]
                            )
                            dot = mu * w[2] + np.sqrt(1 - mu**2) * (
                                np.cos(phi) * w[0] + np.sin(phi) * w[1]
                            )
                            zones = np.where(
                                dot >= np.cos(np.deg2rad(8)),
                                8,
                                np.where(
                                    dot >= np.cos(np.deg2rad(20)),
                                    9,
                                    np.floor(phi * 4 / np.pi),
                                ),
                            )
                            grid = np.where(zones == mode, base, 0)
                        # Keep the full-map spectral normalization across masks.
                        color.values = mi.Float(grid.astype("f").ravel())
                        for seed in range(187, 203) if mode >= -1 else [187, 188]:
                            rows.append(
                                [
                                    idx,
                                    mode,
                                    seed,
                                    2 * np.mean(grid * mu),
                                    *old.prev.meter(sc, 65536, seed)[:, 1],
                                ]
                            )
                    continue
                for seed in [187, 188]:
                    rows.append(
                        [
                            idx,
                            mode,
                            seed,
                            sky_lux,
                            beam,
                            *old.prev.meter(sc, 65536, seed)[:, 1],
                        ]
                    )

            else:
                if motion:
                    w = np.array(solar(h + dt / 3600, date=f"2020-03-{day:02}"))
                q = m.disk(w, n)
                y = sp * old.W / (old.W @ sp)

                mu = abs(q[:, 0])
                ct = np.sqrt(1 - (1 - mu**2) / eta**2)
                r = 0.5 * (
                    ((mu - eta * ct) / (mu + eta * ct)) ** 2
                    + ((eta * mu - ct) / (eta * mu + ct)) ** 2
                )
                one = (1 - r) / (1 + r)

                grid = np.linspace(mu.min(), mu.max(), 16)
                g = (mu - grid[0]) / (grid[-1] - grid[0]) * 15
                i = np.clip(g.astype(int), 0, 14)
                cache = {}

                def integrate(depth):
                    if depth not in cache:
                        table = T ** (
                            depth / np.sqrt(1 - (1 - grid[:, None] ** 2) / eta**2)
                        )
                        data = L @ (table * y).T
                        cache[depth] = one**2 * (
                            data[np.arange(n), i] * (1 - g + i)
                            + data[np.arange(n), i + 1] * (g - i)
                        )
                    return cache[depth]

                for seat, (eye, normal) in enumerate(zip(d.eyes, d.normals)):
                    e = np.tile(eye, (n, 1))
                    e += 0.008 * (
                        uv[:, 0, None] * np.array([-normal[1], normal[0], 0])
                        + uv[:, 1, None] * [0, 0, 1]
                    )
                    v = m.visibility(sc, q, e.T.copy())

                    depth = np.zeros(n)
                    for x in [0.047, 0.026]:
                        p = e + q * ((x - e[:, 0]) / q[:, 0])[:, None]
                        depth += 0.5 * np.where(
                            inside(p[:, 1], p[:, 2]),
                            scales[(p[:, 1] + p[:, 2] >= 7).astype(int)],
                            1.0,
                        )
                    if diagnose and seat == 1 and day == 26 and round(h * 60) == 1002:
                        levels, counts = np.unique(depth, return_counts=True)
                        np.savetxt(
                            out.parent / "218-transfer/depth26.csv",
                            np.c_[levels, counts],
                            delimiter=",",
                        )
                    if feb and key in (4, 5) and seat < 2:
                        # Effective beam-only response per seat, not physical glass.
                        depth[:] = scales[seat]
                    tr = np.zeros(n)
                    for val in np.unique(depth):
                        mask = depth == val
                        tr[mask] = integrate(val)[mask]
                    rows.append(
                        [
                            day,
                            h,
                            *([dt] if motion else []),
                            v.mean(),
                            np.mean(v * tr * np.maximum(0, q @ normal)),
                            *scales,
                            len(cache),
                        ]
                    )
        np.savetxt(
            out
            / (
                "blend.csv"
                if blend
                else "upper-neighbors.csv"
                if upper and neighbors
                else "neighbors.csv"
                if neighbors and not event_only
                else "adaptive.csv"
                if adaptive
                else "event.csv"
                if event_only
                else f"b{key}.csv"
                if meters
                else "../218-transfer/d26.csv"
                if diagnose
                else f"d{key}.csv"
            ),
            rows,
            delimiter=",",
        )
        del sc, u
