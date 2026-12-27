"""Rebuild linear budgets and evaluate on the unmodified film crop."""

import json
import numpy as np
from study128_display import folder, XYZ, save, adapt
from study128_develop import mi, finish, encoded, to_img


REG = (1000, 740, 140, 25)


def read(name):
    return json.loads((folder / ("r132-" + name + ".json")).read_bytes())


def raw(key, i):
    return np.load(folder / f"r132-{key}-{i:03d}.npy", mmap_mode="r")


def take(key, time):
    m = read(key)
    assert m["limit"] >= time
    cum = np.cumsum(m["times"])
    n = int(np.sum(cum < time))
    assert 2 <= n < len(cum), (key, n, time)
    return dict(
        key=key,
        blocks=n,
        seconds=float(cum[n - 1]),
        next=float(cum[n] - cum[n - 1]),
        spp=m["spp"],
        cap=time,
    )


def series(key, n):
    x, y, w, h = REG
    a = read(key)
    if a["patch"]:
        RECT = a["patch"]
        x -= RECT[0]
        y -= RECT[1]
    return np.stack([raw(key, j)[y : y + h, x : x + w] @ XYZ[1] for j in range(n)])


def sums(item):
    n = item["blocks"]
    a = [0.0, 0.0]
    for i in range(n):
        a[i % 2] += np.float64(raw(item["key"], i))
    return a


def count(item, j):
    return (item["blocks"] + (1 - j)) // 2


def assemble(items):
    main = items[0]
    left, right = sums(main)
    imgs = [left / count(main, 0), right / count(main, 1), (left + right) / main["blocks"]]
    if len(items) > 1:
        x, y, w, h = read(items[1]["key"])["patch"]
        region = np.s_[y : y + h, x : x + w]
        add = items[1]
        extra = sums(add)
        for i in (0, 1, 2):
            b = (count(main, i) if i < 2 else main["blocks"]) * main["spp"]
            c = (count(add, i) if i < 2 else add["blocks"]) * add["spp"]
            val = extra[i] if i < 2 else sum(extra)
            combined = (imgs[i][region] * b + val * add["spp"]) / (b + c)
            if add["key"] == "E":
                # Deterministic guard band. All measured pixels retain unit blend.
                yy, xx = np.mgrid[:h, :w]
                alpha = np.minimum(np.minimum(xx, w - 1 - xx) / 10, np.minimum(yy, h - 1 - yy) / 7).clip(
                    0, 1
                )[..., None]
                alpha = alpha**2 * (3 - 2 * alpha)
                combined = imgs[i][region] * (1 - alpha) + combined * alpha
            imgs[i][region] = combined
    return [np.float32(v) for v in imgs]


def stat(a, b, x, reference=None):
    d = abs(a - b)
    out = dict(
        mean=x.mean(),
        med=np.median(d),
        avg=d.mean(),
        p99=np.percentile(d, 99),
        peak=d.max(),
        bright=np.sort(x.ravel())[-10:].sum() / x.sum(),
    )
    if reference is not None:
        h, k = reference
        delta = abs(x - (h + k) / 2)
        out.update(
            mae=delta.mean(),
            refmedian=np.median(delta),
            p99_ref=np.percentile(delta, 99),
            cross=np.mean((x - h) * (x - k)),
        )
    return {k: float(v) for k, v in out.items()}


def review(name, items, den, ref=None, write=True, frames=None):
    x, y, w, h = REG
    sl = np.s_[y : y + h, x : x + w]
    a, b, v = assemble(items) if frames is None else frames
    roi = [z[sl] @ XYZ[1] for z in (a, b, v)]
    info = dict(items=items, tea=stat(*roi, reference=ref))
    film = abs((a - b) @ XYZ[1])
    info["frame"] = dict(avg=float(film.mean()), p99=float(np.percentile(film, 99)))
    if write:

        def develop(z):
            q = finish(z, den, 3800, -0.45, 0.0017, True, True, "xyz")[1]
            return encoded(q, -0.45, 0.0017, True, shoulder=1.0)

        shown = develop(v)
        code = encoded(v @ np.float32(adapt(3800).T), -0.45, 0.0017, True, shoulder=1.0)
        save(name + "-photo", to_img(shown))
        save(name + "-raw", to_img(code))
        err = abs(develop(a) - develop(b)) * 255
        info.update(tea_code=float(err[sl].mean()), frame_code=float(err.mean()))
        np.save(folder / (name + "-roi.npy"), np.array(roi))
        from PIL import Image

        save(
            name + "-diff",
            Image.fromarray(
                np.uint8(np.round(255 * np.clip(np.arcsinh(film * 1e6) / np.arcsinh(25.0), 0, 1)))
            ),
        )
        path = str(folder / (name + ".exr"))
        mi.Bitmap(np.ascontiguousarray(v)).write(path)
        np.testing.assert_array_equal(v, np.array(mi.Bitmap(path)))
    print(
        name,
        round(sum(i["seconds"] for i in items), 2),
        [i["blocks"] * i["spp"] for i in items],
        *(round(q * 1e6, 5) for q in list(info["tea"].values())[:5]),
        round(info.get("tea_code", 0), 3),
        flush=True,
    )
    return info


def settings(t):
    return {
        "A": [take("A", t)],
        "B": [take("B", t)],
        "C": [take("C", t)],
        "P": [take("A", 2 * t / 3), take("P", t / 3)],
        "D": [take("C", 2 * t / 3), take("D", t / 3)],
    }


def main(write=True):
    mi.set_variant("cuda_ad_spectral")
    den = mi.OptixDenoiser(input_size=mi.ScalarVector2u(1920, 1080)) if write else None
    import sys

    focus = "--focus" in sys.argv
    metrics = read("metrics") if focus else {}
    for t in (30, 60):
        modes = {"E": [take("C", 2 * t / 3), take("E", t / 3)]} if focus else settings(t)
        for k, items in modes.items():
            n = f"r132-{t}{k}"
            metrics[n] = review(n, items, den, write=write)
            if write:
                (folder / "r132-metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    import sys

    main("--quick" not in sys.argv)
