from analysis133 import choose, split, blend, review, folder, mi, XYZ, meta
from PIL import Image
import json, sys
import numpy as np

plan = np.load(folder / "r134-plan.npz")
ids = plan["ids"]
count = plan["count"]
center = (ids % 1920 >= 1000) & (ids % 1920 < 1140) & (ids // 1920 >= 740) & (ids // 1920 < 765)
assert center.sum() == 3500


def combine(m, p, local_only=False):
    if p["key"] == "E":
        return blend(m, p)
    full, b = split(m)
    more, c = split(p)
    reps = count if p["key"] == "V" else np.full_like(count, 4)
    if p["key"] == "W":
        reps = np.load(folder / "r134-shared.npz")["count"]
        if not local_only:
            prefix, _ = split(dict(m, blocks=4))
            for i in range(3):
                full[i].reshape(-1, 3)[ids] -= prefix[i].reshape(-1, 3)[ids]
    for j in range(3):
        retained = b[j] - ([2, 2, 4][j] if p["key"] == "W" else 0)
        assert retained > 0
        full[j] /= b[j]
        v = full[j].reshape(-1, 3)
        add = np.add.reduceat(more[j].reshape(-1, 3), np.cumsum(reps) - reps, axis=0)
        n = b[j] * m["spp"]
        if local_only:
            v[ids] = add / (c[j] * reps[:, None])
        else:
            v[ids] = (v[ids] * n + add * p["spp"]) / (
                retained * m["spp"] + c[j] * p["spp"] * reps[:, None]
            )
        full[j] = np.float32(full[j])
    return full


def main(write):
    mi.set_variant("cuda_ad_spectral")
    den = mi.OptixDenoiser(input_size=mi.ScalarVector2u(1920, 1080)) if write else None
    img = np.zeros(1920 * 1080, np.uint8)
    img[ids] = count * 255 // count.max()
    Image.fromarray(img.reshape(1080, 1920)[690:800, 910:1230]).save(folder / "r134-mask.png")
    ref = [np.load(folder / f"r132-ref-{i}.npy") @ XYZ[1] for i in "ab"]
    data = dict(
        hist=[np.bincount(count[v]).tolist() for v in (center, ~center)],
        runs={},
        times={k: meta(k, 134)["times"] for k in "CETV"},
    )
    keys = "ETV"
    if "--shared" in sys.argv:
        keys = "X" if "--local" in sys.argv else "UW"
        data = meta("results", 134)
        data["times"].update({k: meta(k, 134)["times"] for k in "UW"})
        shared = np.load(folder / "r134-shared.npz")
        np.testing.assert_array_equal(ids, shared["ids"])
        w = shared["count"]
        data["shared"] = [np.bincount(w[v]).tolist() for v in (center, ~center)]
        img[ids] = w * 255 // w.max()
        Image.fromarray(img.reshape(1080, 1920)[690:800, 910:1230]).save(folder / "r134-shared.png")
    for t in (30, 60):
        for k in keys:
            m = choose("C", 2 * t / 3, 134)
            p = choose("W" if k == "X" else k, t - m["seconds"] if k in "UWX" else t / 3, 134)
            a, b, v = combine(m, p, local_only=k == "X")
            name = f"r134-{t}{k}"
            r = review(name, [m, p], den, ref, write=write, frames=(a, b, v))
            e = abs((a - b) @ XYZ[1]).ravel()[ids]
            r.update(
                wet=float(e.mean()), outer=float(e[~center].mean()), wet99=float(np.percentile(e, 99))
            )
            print(
                k,
                *[round(x * 1e6, 6) for x in [r["wet"], r["outer"], r["frame"]["avg"], r["tea"]["mae"]]],
                r.get("frame_code"),
                flush=True,
            )
            data["runs"][str(t) + k] = r
            if write:
                (folder / "r134-results.json").write_text(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main("--quick" not in sys.argv)
