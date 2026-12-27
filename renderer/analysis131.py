"""Per-path diagnostics and camera noise in unquantized scene-linear Y."""

import json
import numpy as np
from study128_display import folder, XYZ, save, adapt
from study128_fidelity import read, load
from study128_develop import to_img, encoded, mi, finish
from PIL import Image


def passes(k, n=None, rect=None):
    cfg = read(k)
    n = n or cfg["blocks"]
    x, y, w, h = rect or (1000, 740, 140, 25)
    if cfg["patch"]:
        x -= cfg["patch"][0]
        y -= cfg["patch"][1]
    assert x >= 0 and y >= 0
    return np.stack([load(f"{k}-pass-{i:03d}")[y : y + h, x : x + w] @ XYZ[1] for i in range(n)])


def stats(x):
    a, b = x[::2].mean(0), x[1::2].mean(0)
    d = abs(a - b)
    z = x.mean(0)
    return dict(
        mean=float(z.mean()),
        split=float(d.mean()),
        rel=float(d.mean() / z.mean()),
        tail=float(np.percentile(d, 99)),
        med=float(np.median(d)),
        peak=float(d.max()),
        variance=float(x.var(0, ddof=1).mean()),
        means=x.mean((1, 2)).tolist(),
    )


def routes():
    result = []
    for i in range(2):
        d = {}
        for k in ["all", "env", "nee", "surface", "other"]:
            name = f"q131-{k}{i}"
            meta = read(name)
            assert (
                meta["route"] == k
                and meta["seed"] == 22220
                and meta["blocks"] == 8
                and meta["spp"] == 1024
            )
            v = passes(name)
            d[k] = v if k in ("env", "all") else v - d["env"]
        total = sum(d[k] for k in d if k != "all")
        closure = float(np.abs(d["all"] - total).mean() / d["all"].mean())
        assert closure < 1.0e-4
        result.append(dict(closure=closure, types={k: stats(v) for k, v in d.items()}))
        for k, v in d.items():
            im = np.clip(np.arcsinh(np.maximum(0, v.mean(0)) * 1e6) / np.arcsinh(25.0), 0, 1)
            Image.fromarray(np.uint8(np.round(255 * im))).resize(
                (840, 150), Image.Resampling.NEAREST
            ).save(folder / f"q131-{k}{i}-view.png")
    return result


def display(name):
    v = load(name + "-mean")
    mi.set_variant("cuda_ad_spectral")
    den = mi.OptixDenoiser(input_size=mi.ScalarVector2u(1920, 1080))

    def encode(x):
        return encoded(x, -0.45, 0.0017, True, shoulder=1.0)

    def develop(x):
        a = finish(x, den, 3800, -0.45, 0.0017, True, True, "xyz")[1]
        return encode(a)

    rgb = develop(v)
    raw = encode(v @ np.float32(adapt(3800).T))
    save(name + "-photo", to_img(rgb))
    save(name + "-raw", to_img(raw))
    path = str(folder / (name + "-linear.exr"))
    mi.Bitmap(np.ascontiguousarray(v)).write(path)
    np.testing.assert_array_equal(v, np.array(mi.Bitmap(path)))
    a, b = [develop(load(name + "-" + k)) for k in "ab"]
    residual = abs(a - b) * 255.0
    return dict(photo_mae=float(residual.mean()), photo_tea=float(residual[740:765, 1000:1140].mean()))


def evaluate(group):
    cases = {}
    for i in (0, 1):
        name = f"q131-{group}{i}"
        m = read(name)
        assert m["measured"] == 0.18 and m["brush"] and m["grain"] and m["mix"] == (0.0, 0.32)[i]
        x = passes(name)
        case = dict(
            blocks=m["blocks"],
            spp=m["spp"],
            budget=m["budget"],
            seconds=m["seconds"],
            rejected=m["rejected"],
            seed=m["seed"],
            tea=stats(x),
        )
        if group == "race":
            case.update(display(name))
            for key, rect in [("metal", (1160, 952, 160, 44)), ("pot", (1280, 534, 310, 225))]:
                case[key] = stats(passes(name, rect=rect))
        cases[name] = case
    # Repeat complementary splits without resampling pixels. Conditional on the
    # acquired blocks only, this is not a population confidence interval.
    n = min(c["blocks"] // 2 * 2 for c in cases.values())
    rng = np.random.default_rng(131)
    w = np.array([rng.permutation([1.0, -1.0] * (n // 2)) for _ in range(256)]) * (2 / n)
    for name, c in cases.items():
        a = passes(name, n).reshape(n, -1)
        e = abs(w @ a)
        c["splits"] = e.mean(1).tolist()
        c["tails"] = np.percentile(e, 99, axis=1).tolist()
        c["matched"] = n
    return cases


def combine():
    results = {}
    for i in (0, 1):
        b = f"q131-race{i}"
        l = f"q131-local{i}"
        dest = f"q131-full{i}"
        f, t = read(b), read(l)
        for key in (
            "mix",
            "measured",
            "grain",
            "brush",
            "mis",
            "width",
            "depth",
            "ch",
            "wax",
            "layout",
            "focus",
            "hdri",
        ):
            assert f[key] == t[key]
        assert t["patch"] == [912, 672, 320, 128] and f["seed"] + f["blocks"] <= t["seed"]
        nr = f["spp"] * f["blocks"]
        nt = t["spp"] * t["blocks"]
        region = np.s_[672:800, 912:1232]
        for key in ("mean", "a", "b"):
            v = load(b + "-" + key).copy()
            u = load(l + "-" + key)

            def num(z):
                return z["spp"] * (
                    z["blocks"] if key == "mean" else ((z["blocks"] + int(key == "a")) // 2)
                )

            p, q = num(f), num(t)
            v[region] = (np.float64(v[region]) * p + np.float64(u) * q) / (p + q)
            np.save(folder / (dest + "-" + key + ".npy"), v)
        item = dict(full=nr, crop=nt, seconds=sum(f["seconds"]) + sum(t["seconds"]))
        (folder / (dest + ".json")).write_text(json.dumps(item))
        y = [load(dest + "-" + k)[740:765, 1000:1140] @ XYZ[1] for k in ["a", "b"]]
        item["tea"] = stats(np.stack(y))
        item["tea"]["mean"] = float((load(dest + "-mean")[740:765, 1000:1140] @ XYZ[1]).mean())
        item.update(display(dest))
        results[dest] = item
    return results


def main():
    import sys

    data = dict(routes=routes(), pilot=[])
    for i in range(3):
        k = f"q131-test{i}"
        data["pilot"].append(dict(seconds=sum(read(k)["seconds"]), tea=stats(passes(k))))
    for key in sys.argv[1:]:
        data[key] = evaluate(key)
    if "local" in data and "race" in data:
        data["full"] = combine()
    (folder / "results131.json").write_text(json.dumps(data, allow_nan=False, indent=2))
    for t in data["routes"]:
        print("residual", t["closure"])
        print(
            [(k, round(v["mean"] * 1e6, 4), round(v["split"] * 1e6, 4)) for k, v in t["types"].items()]
        )


if __name__ == "__main__":
    main()
