"""Compare common random numbers. FHD reconstruction stays linear until review."""

from precision135 import (
    folder,
    SEEDS,
    np,
    json,
    ids,
    center,
    blocks,
    path,
    counts,
    capture,
    sums,
    combine,
    exact,
    time,
    XYZ,
)
from full135 import HOLD, VALID
from analysis132 import review, mi
from PIL import Image


def evaluate(write=True, validate=False):
    info = json.loads((folder / "r135-cov.json").read_bytes())
    cov = np.array(info["cov"])
    info.update(seeds=list(SEEDS), held=list(HOLD), runs={}, cutoff=0.02)
    mi.set_variant("cuda_ad_spectral")
    den = mi.OptixDenoiser(input_size=mi.ScalarVector2u(1920, 1080)) if write else None
    ref = [np.load(folder / f"r132-ref-{k}.npy") @ XYZ[1] for k in "ab"]
    if validate:
        info = json.loads((folder / "r135-results.json").read_bytes())
        info.update(validation=list(VALID), inflation=4.0)
    for seed in VALID if validate else SEEDS + HOLD:
        n, k, dt, base = blocks(seed)
        a, b, nc, nl = capture(seed)
        start = time.perf_counter()
        v, w = combine(cov, a, b, nc, nl)
        # The relative variance reduction versus local is w under the model.
        enabled = w[2] >= info["cutoff"]
        out = np.where(enabled[None, :, None], v, b)
        if validate:
            adjusted = cov.copy()
            adjusted[0] *= info["inflation"]
            robust, wr = combine(adjusted, a, b, nc, nl)
        cost = time.perf_counter() - start
        idx = ids[enabled]
        image = np.zeros(1920 * 1080, dtype=np.uint8)
        image[idx] = np.uint8(np.minimum(255, w[2, enabled] * 1000))
        Image.fromarray(image.reshape(1080, 1920)[690:800, 910:1230]).save(path(seed, "weight.png"))
        ways = dict(X=(b, dt, k), I=(v, dt + cost, k), G=(out, dt + cost, k))
        if validate:
            ways["R"] = (robust, dt + cost, k)
            image[ids] = np.uint8(np.minimum(255, wr[2] * 4000))
            Image.fromarray(image.reshape(1080, 1920)[690:800, 910:1230]).save(path(seed, "robust.png"))
        if seed in SEEDS:
            exact_img, extra, pairs = exact(seed, cov)
            ways["P"] = (exact_img, base + extra, pairs)
        full = sums(seed, "C", n)
        frames = [np.float32(z / i).reshape(1080, 1920, 3) for z, i in zip(full, counts(n))]
        del full
        detail = dict(
            n=n,
            k=k,
            weights=[w[2, region].mean() for region in (center, ~center)],
            enabled=[int(enabled[region].sum()) for region in (center, ~center)],
            cost=cost,
            metrics={},
        )
        if validate:
            detail["robust_weights"] = [wr[2, i].mean() for i in (center, ~center)]
        for mode, (rgb, seconds, p) in ways.items():
            for frame, y in zip(frames, rgb):
                frame.reshape(-1, 3)[ids] = y
            title = f"r135-{seed}-{mode}"
            show = write and (
                (validate and mode in "XR")
                or ((seed in HOLD and mode in "XG") or (seed == SEEDS[0] and mode in "XPIG"))
            )
            item = dict(seconds=seconds, spp=128, blocks=p)
            result = review(title, [item], den, ref, write=show, frames=frames)
            noise = abs((rgb[0] - rgb[1]) @ XYZ[1])
            result.update(
                seconds=seconds,
                wet=noise.mean(),
                outer=noise[~center].mean(),
                wet99=np.percentile(noise, 99),
            )
            detail["metrics"][mode] = result
            print(
                title, seconds, result["frame"]["avg"], result["wet"], result["tea"]["avg"], flush=True
            )
        info["runs"][str(seed)] = detail
        (folder / ("r135-results.json" if write else "r135-quick.json")).write_text(
            json.dumps(info, indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    import sys

    evaluate("--quick" not in sys.argv, "--validate" in sys.argv)
