"""Resplit the same capture. This is a sensitivity test, not new trials."""

from analysis134 import meta, folder, ids, center, XYZ, np, json


def read(k, n):
    return np.load(folder / f"r134-{k}-{n:03}.npy", mmap_mode="r").reshape(-1, 3)


def main():
    data = meta("results", 134)
    shared = np.load(folder / "r134-shared.npz")
    sig = shared["sigma"]
    reps = shared["count"]
    floor = np.where(center, 5, 2)
    s = np.minimum(sig, np.quantile(sig, 0.95))
    raw = ids // 1920
    col = ids % 1920
    # Independent validation of spatial weighting and discrete optimum
    raster = np.full((1080, 1920), np.nan)
    raster[raw, col] = s * s
    local = np.lib.stride_tricks.sliding_window_view(raster, (5, 5))[raw - 2, col - 2]
    var = (0.25 * s * s + 0.75 * np.nanmean(local, axis=(1, 2))) * np.where(center, 1.4**2, 1.0)
    highest = (var / (reps * (reps + 1)))[reps < floor + 10].max()
    lowest = (var / (reps * (reps - 1)))[reps > floor].min()
    assert lowest >= highest * (1 - 1e-10)
    data["marginal"] = [float(lowest), float(highest)]
    rng = np.random.default_rng(134)
    for t in (30, 60):
        r = data["runs"][str(t) + "W"]
        m, p = r["items"]
        whole = np.stack([read("C", i)[ids] @ XYZ[1] for i in range(m["blocks"])])
        assert m["blocks"] > 5
        full_perm = np.stack([rng.permutation(m["blocks"]) for i in range(128)])
        order = np.stack([rng.permutation(p["blocks"]) for i in range(128)])
        for k in "UWX":
            item = data["runs"][str(t) + k]
            n = item["items"][1]["blocks"]
            if n != p["blocks"]:
                order = np.stack([rng.permutation(n) for i in range(128)])
            w = reps if k in "WX" else np.full_like(reps, 4)
            first = {"U": 0, "W": 4, "X": len(whole)}[k]
            sums = np.stack(
                [
                    np.add.reduceat(read("W" if k == "X" else k, i) @ XYZ[1], w.cumsum() - w)
                    for i in range(n)
                ]
            )

            def pair(idx, jdx):
                return (whole[idx].sum(0) * 32 + sums[jdx].sum(0) * 128) / (
                    len(idx) * 32 + len(jdx) * w * 128
                )

            diffs = []
            for a, b in zip(full_perm, order):
                a = a[a >= first]
                err = abs(pair(a[::2], b[::2]) - pair(a[1::2], b[1::2]))
                diffs.append([err.mean(), err[center].mean(), np.percentile(err[center], 99)])
            item["resplit"] = np.array(diffs).tolist()
    (folder / "r134-audit.json").write_text(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    main()
