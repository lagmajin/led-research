"""How much error remains after a denoiser? Cross two independent film estimates.
All metrics use pre-quantization values. No actual photograph is used as truth.
"""

import json
import numpy as np
from study128_display import XYZ, adapt, folder, save
from study128_develop import encoded, finish, to_img, mi

CROPS = {
    "image": (0, 0, 1920, 1080),
    "flame": (770, 38, 824, 112),
    "taper": (775, 112, 815, 266),
    "plate": (199, 756, 650, 941),
    "wood": (1580, 892, 1870, 1030),
    "linen": (25, 825, 170, 955),
    "gilt": (925, 675, 1235, 798),
    "pot": (1281, 534, 1593, 759),
    "wall": (200, 82, 490, 361),
}


def read(f):
    return json.loads((folder / (f + ".json")).read_text())


def load(k):
    return np.load(folder / (k + ".npy"), mmap_mode="r")


def case():
    train, test = "cafe-fine", "cafe-ref"
    a, b = read(train), read(test)
    for record in (a, b):
        record.setdefault("sampler", "independent")
    varying = ["name", "blocks", "seconds", "setup", "seed"]
    for k in set(a) | set(b):
        if k not in varying:
            assert a.get(k) == b.get(k), (k, a.get(k), b.get(k))
    assert a["seed"] + a["blocks"] <= b["seed"] and b["blocks"] % 2 == 0
    assert a["blocks"] == 48 and a["spp"] == 32
    cfg = read(train + "-develop")
    verify = read(test + "-develop")
    assert all(cfg[key] == verify[key] for key in ("ev", "wb", "scatter", "hdr", "film", "space"))
    assert cfg["space"] == "xyz" and cfg["hdr"]
    wb = adapt(cfg["wb"])
    back = np.linalg.inv(wb).T @ XYZ[1]

    def codes(x):
        return encoded(x, cfg["ev"], cfg["scatter"], cfg["film"]) * 255.0

    camera = np.float32(wb.T)
    raw = load(test + "-mean")
    truth = codes(raw @ camera)
    f, g = [load(test + "-" + s) @ XYZ[1] for s in "ab"]
    ref = (f + g) * 0.5
    mi.set_variant("cuda_ad_spectral")
    den = mi.OptixDenoiser(input_size=mi.ScalarVector2u(1920, 1080))
    study = dict(
        regions=CROPS,
        reference_spp=b["spp"] * b["blocks"],
        reference_seconds=sum(b["seconds"]),
        reference_seed=b["seed"],
        source_seed=a["seed"],
        timing={},
        values={},
    )

    def measurement(caption, linear, c):
        y = linear @ back
        error = np.abs(c - truth)
        residual = (y - f) * (y - g)
        result = {}
        for region, (x0, y0, x1, y1) in CROPS.items():
            patch = np.s_[y0:y1, x0:x1]
            r = ref[patch]
            se = float(residual[patch].mean() / r.mean() ** 2)
            d = error[patch]
            result[region] = dict(
                mae=float(d.mean(dtype=np.float64)),
                p95=float(np.percentile(d, 95)),
                p999=float(np.percentile(d, 99.9)),
                mse_norm=se,
                signed_sqrt_percent=float(100 * np.sign(se) * np.sqrt(abs(se))),
                shift_percent=float(100 * (y[patch] - r).mean() / r.mean()),
            )
        table = study["values"]
        table[caption] = result
        print(
            caption,
            *(f"{key} {v['mae']:.4f} {v['signed_sqrt_percent']:.4f}" for key, v in result.items()),
            flush=True,
        )
        if caption in ("raw-1536", "den-1536"):
            # Mean absolute difference in sRGB codes. 16 levels or more is white.
            diff = np.minimum(1.0, error.mean(axis=2) / 16.0)
            save("resid-" + caption, to_img(diff))

    total = np.zeros(raw.shape, np.float64)
    for i in range(a["blocks"]):
        total += load(f"{train}-pass-{i:03d}")
        n = i + 1
        if n not in (2, 8, 24, 48):
            continue
        count = n * a["spp"]
        study["timing"][count] = sum(a["seconds"][:n])
        x = np.float32(total / n)
        if n == 48:
            # Float64 reduction order may flip the last bit of a rounded average.
            np.testing.assert_allclose(x, load(train + "-mean"), rtol=2e-7, atol=1e-19)
            x = load(train + "-mean")
        linear = x @ camera
        measurement(f"raw-{count}", linear, codes(linear))
        c, z = finish(x, den, cfg["wb"], cfg["ev"], cfg["scatter"], True, True, "xyz")
        measurement(f"den-{count}", z, c * 255.0)
        if n in (2, 8):
            save(f"budget-{count}", to_img(c))
    # The reference has noise too, report its two independent halves in the same units.
    split = np.abs(codes(load(test + "-a") @ camera) - codes(load(test + "-b") @ camera))
    study["reference_split_mae"] = float(split.mean(dtype=np.float64))
    study["reference_half_spp"] = b["spp"] * b["blocks"] // 2
    change = study["values"]
    assert (
        np.isfinite(truth).all()
        and change["raw-64"]["image"]["mae"] > change["raw-1536"]["image"]["mae"]
    )
    print("reference split", study["reference_split_mae"])
    (folder / "fidelity.json").write_text(json.dumps(study, indent=2, allow_nan=False))


if __name__ == "__main__":
    case()
