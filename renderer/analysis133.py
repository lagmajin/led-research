from analysis132 import review, folder, XYZ, mi
import numpy as np
import json
from PIL import Image


def file(k, end, series=133):
    return folder / f"r{series}-{k}{end}"


def meta(k, series=133):
    return json.loads(file(k, ".json", series).read_bytes())


def choose(k, budget, series=133):
    cfg = meta(k, series)
    pilot = cfg.get("pilot", 0)
    elapsed = np.cumsum(cfg["times"]) + pilot
    n = int(np.sum(elapsed < budget))
    assert 2 <= n < len(elapsed), (k, n, budget)
    return dict(
        key=k,
        series=series,
        blocks=n,
        spp=cfg["spp"],
        seconds=float(elapsed[n - 1]),
        pilot=pilot,
        next=float(elapsed[n]),
    )


def split(item):
    k = item["key"]
    a = [0.0, 0.0]
    n = item["blocks"]
    for i in range(n):
        a[i % 2] += np.float64(np.load(file(k, f"-{i:03}.npy", item.get("series", 133))))
    return [a[0], a[1], sum(a)], np.array([(n + 1) // 2, n // 2, n])


def blend(main, extra):
    full, b = split(main)
    more, c = split(extra)
    k = extra["key"]
    if k == "E":
        y, x = np.mgrid[:40, :160]
        ids = (y + 732) * 1920 + x + 990
        alpha = np.minimum(np.minimum(x, 159 - x) / 10, np.minimum(y, 39 - y) / 7).clip(0, 1)
        alpha = (alpha * alpha * (3 - 2 * alpha)).reshape(-1, 1)
    else:
        ids = np.load(file(k, "-ids.npy"))
        alpha = 1.0
    ids = ids.ravel()
    for j in range(3):
        full[j] /= b[j]
        v = full[j].reshape(-1, 3)
        weight = c[j] * extra["spp"] / (b[j] * main["spp"] + c[j] * extra["spp"])
        v[ids] += alpha * weight * (more[j].reshape(-1, 3) / c[j] - v[ids])
        full[j] = np.float32(full[j])
    return full


def main():
    mi.set_variant("cuda_ad_spectral")
    den = mi.OptixDenoiser(input_size=mi.ScalarVector2u(1920, 1080))
    ids = np.load(file("T", "-ids.npy"))
    np.testing.assert_array_equal(ids, np.load(file("N", "-ids.npy")))
    mask = np.zeros(1920 * 1080, bool)
    mask[ids] = True
    mask = mask.reshape(1080, 1920)
    Image.fromarray(mask[690:800, 910:1230]).save(file("mask", ".png"))
    ref = [np.load(folder / f"r132-ref-{i}.npy") @ XYZ[1] for i in "ab"]
    data = dict(pixels=len(ids), confusion=meta("trace-C")["confusion"], runs={})
    for t in (30, 60):
        for k in "ENT":
            m = choose("C", t * 2 / 3)
            p = choose(k, t / 3)
            a, b, v = blend(m, p)
            name = f"r133-{t}{k}"
            r = review(name, [m, p], den, ref, write=k != "N", frames=(a, b, v))
            e = abs((a - b) @ XYZ[1])
            r.update(
                wet=float(e[mask].mean()),
                dry=float(e[~mask].mean()),
                wet99=float(np.percentile(e[mask], 99)),
            )
            print(k, r["wet"], r["frame"], r["tea"]["mae"], r.get("frame_code"), flush=True)
            data["runs"][str(t) + k] = r
            file("results", ".json").write_text(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
