"""Compare QMC and independent sampling before/after the same display process.
The fixed-time case replays prefixes of the recorded blocks. It isn't a live
deadline scheduler or a claim about future GPU throughput.
"""

import json
import numpy as np
from study128_fidelity import load, read, CROPS
from study128_develop import encoded, finish, to_img
from study128_display import adapt, XYZ, folder, save
from office_realistic import mi

SAMPLERS = ["independent", "multijitter", "ldsampler", "stratified"]
ROIS = {
    "image": CROPS["image"],
    "wax": CROPS["taper"],
    "gilt": CROPS["gilt"],
    "pot": CROPS["pot"],
    "wood": CROPS["wood"],
    "wall": CROPS["wall"],
}
REFERENCE = "cafe-rr-ref"


def setup():
    mi.set_variant("cuda_ad_spectral")
    d = mi.OptixDenoiser(input_size=mi.ScalarVector2u(1920, 1080))
    m = read(REFERENCE + "-develop")
    opts = dict(ev=m["ev"], scatter=m["scatter"], film=m["film"])
    matrix = np.float32(adapt(m["wb"]).T)

    def plain(v):
        return encoded(v @ matrix, **opts)

    def den(v):
        return finish(v, d, m["wb"], hdr=True, space="xyz", **opts)[0]

    return plain, den


def stats(x, y, truth, expected):
    """RGB display errors and linear signed Y residual, only the latter is photometric."""
    err = abs(y - truth) * 255.0
    Y = x @ np.float32(XYZ[1])
    metrics = {}
    for key, (l, t, r, b) in ROIS.items():
        reg = np.s_[t:b, l:r]
        diff = err[reg]
        mean = expected[reg].mean()
        metrics[key] = dict(
            mae=float(diff.mean(dtype=np.float64)),
            tail=float(np.percentile(diff, 99.9)),
            bias_pct=float(100 * (Y[reg] - expected[reg]).mean() / mean),
            linear_mad_pct=float(100 * abs(Y[reg] - expected[reg]).mean() / mean),
        )
    return metrics


def evaluate():
    plain, den = setup()
    record = read(REFERENCE)
    assert record["depth"] == -1 and record["blocks"] == 256 and record["spp"] == 32
    ref = load(REFERENCE + "-mean")
    truth = plain(ref)
    expected = ref @ XYZ[1]
    cases = {}
    for kind in SAMPLERS:
        name = "cafe-" + kind
        x = read(name)
        assert x["sampler"] == kind and x["seed"] == 43000 and x["spp"] == 16 and x["blocks"] == 96
        for key in record:
            if key not in ["name", "blocks", "spp", "seed", "setup", "seconds", "sampler"]:
                assert x[key] == record[key], key
        elapsed = np.cumsum(x["seconds"])
        assert elapsed[-1] > 80
        stop = int((elapsed <= 80).sum())
        assert 0 < stop < len(elapsed)
        prefix = np.zeros_like(ref, dtype=np.float64)
        for i in range(stop):
            prefix += load(f"{name}-pass-{i:03d}")
        dev = read(name + "-develop")
        cases[kind] = dict(
            split_raw=dev["split_abs_code_raw"], split_post=dev["split_abs_code_optix"], setup=x["setup"]
        )
        for mode, X, n in [("time", np.float32(prefix / stop), stop), ("spp", load(name + "-mean"), 96)]:
            code = den(X)
            if mode == "time":
                save("time-" + kind, to_img(code))
            pre = stats(X, plain(X), truth, expected)
            post = stats(X, code, truth, expected)
            for area in post.values():
                area.pop("linear_mad_pct")
                area.pop("bias_pct")
            print(
                kind,
                mode,
                n * 16,
                round(elapsed[n - 1], 4),
                *(round(t[k]["mae"], 5) for t in (pre, post) for k in ROIS),
                flush=True,
            )
            cases[kind][mode] = dict(spp=16 * n, seconds=elapsed[n - 1], raw=pre, denoised=post)
    result = dict(
        reference=REFERENCE,
        reference_spp=record["blocks"] * record["spp"],
        reference_seconds=float(sum(record["seconds"])),
        rectangles=ROIS,
        budget=80,
        cases=cases,
    )
    (folder / "budget.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    return result


if __name__ == "__main__":
    evaluate()
