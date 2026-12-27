"""Optional display-only treatment. Signed spectral HDR is always saved separately."""

import json
import argparse
import cv2
import numpy as np
from study128_display import adapt, XYZ, folder, save
from PIL import Image
from office_realistic import mi

# Linear sRGB -> linear BT.2020 for denoising. Both use D65.
TO_WIDE = np.array(
    [[0.627404, 0.329282, 0.043314], [0.069097, 0.919540, 0.011363], [0.016391, 0.088013, 0.895596]],
    np.float32,
)


def suppress(name, idx, mean):
    """Limit only isolated *block* peaks. Do not interpret the result as radiometry."""
    ymax = np.zeros(mean.shape[:2], np.float32)
    peak = np.zeros_like(mean)
    for i in idx:
        v = np.load(folder / f"{name}-pass-{i:03d}.npy", mmap_mode="r")
        y = v @ np.float32(XYZ[1])
        brighter = y > ymax
        peak[brighter] = v[brighter]
        np.maximum(y, ymax, out=ymax)
    n = len(idx)
    rest = (mean * n - peak) / (n - 1)
    y = np.maximum(rest @ np.float32(XYZ[1]), 0)
    # Only reduce outliers inconsistent with the rest of the passes and neighbors.
    lim = 10 * np.maximum(y, cv2.medianBlur(y, 3)) + 2e-8
    amount = np.minimum(lim / np.maximum(ymax, 1e-20), 1)
    changed = mean - (1.0 - amount[..., None]) * peak / n
    return changed, float((amount < 1.0).mean())


def encoded(x, ev=0, scatter=0.0022, film=False, shoulder=None):
    # Spread positive, linear exposure before mapping to the display range.
    scale = x.shape[1] / 1920
    if scatter:
        # Gaussian wings at 3 scales. Reflect across the image boundary.
        soft = cv2.resize(x, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        mid = cv2.GaussianBlur(soft, (0, 0), sigmaX=5 * scale)
        far = cv2.GaussianBlur(soft, (0, 0), sigmaX=16 * scale)
        wing = cv2.resize(
            0.31 * mid + 0.14 * far, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_LINEAR
        )
        x = (1 - scatter) * x + scatter * (0.55 * cv2.GaussianBlur(x, (0, 0), sigmaX=5 * scale) + wing)
    x = x * (2.0**ev * 75000)
    y = np.maximum(x @ np.float32(XYZ[1]), 0.0)
    limit = y / np.maximum(y - np.minimum(x.min(2), 0), 1e-10)
    # A subtle decrease in chroma protects red/orange highlights.
    chroma = 0.985 / (1 + 0.006 * y) if film else 0.88 / (1 + 0.11 * y)
    x = np.maximum(0, y[..., None] + (x - y[..., None]) * (chroma * limit)[..., None])
    if shoulder is not None and shoulder != "luma":
        if shoulder <= 0:
            raise ValueError("The shoulder threshold must be positive.")
        x = np.minimum(x, shoulder) + shoulder * np.log(np.maximum(1., x / shoulder))
    t = x**1.13
    t = t / (1.0 + t)
    if shoulder == "luma":
        # Match the original neutral slope at Y=1. Compress chroma along the
        # constant-luminance line and blend in only above diffuse levels.
        u = np.log(np.maximum(y, 1.0))
        v = y**1.13
        target = np.where(y < 1., v/(1+v), 1-.5*np.exp(-.565*u/np.sqrt(1+.78*u)))
        d = x/np.maximum(y[...,None],1.e-9)-1.
        room = np.maximum(1.-target, 1.e-8)
        gain = target / (1. + target * np.maximum(d.max(2),0.) / room)
        mapped = target[...,None] + d * gain[...,None]
        f = np.clip((y-.25)/.75,0.,1.)
        mix = (f*f*(3.-2.*f))[...,None]
        t = t*(1.-mix)+mapped*mix
    return np.where(t < 0.0031308, 12.92 * t, 1.055 * t ** (1 / 2.4) - 0.055)


def finish(d, den, wb, ev, scatter=0.0022, hdr=False, film=False, space="wide"):
    # Avoid fitting the denoiser to a maximum set by a tiny visible flame.
    # Narrow bands can lie outside BT.2020 as well as sRGB. XYZ values are
    # nonnegative before adaptation for a physical, nonnegative spectrum.
    m = XYZ if space == "xyz" else TO_WIDE @ adapt(wb)
    inv = adapt(wb) @ np.linalg.inv(XYZ) if space == "xyz" else np.linalg.inv(TO_WIDE)
    w = d @ np.float32(m.T)
    b = np.maximum(0.0, w) * 75000
    # Preserve the raw high-luminance source; reduce the denoiser's dynamic range.
    gain = np.minimum(1.0, 8.0 / np.maximum(b.max(2), 1e-10))
    smooth = np.array(den(mi.Bitmap(np.float32(b * gain[..., None])))) / 75000
    # No gain inversion where straddling the hot edge can generate halos.
    level = b.max(2)
    if hdr:
        # Two linear denoising ranges. Only the low range gets a ceiling.
        # Use the high range to estimate transitions without promoting speckles.
        bright = np.array(den(mi.Bitmap(np.float32(b / 512)))) * (512 / 75000.0)
        gate = np.maximum(bright.max(2) * 75000, smooth.max(2) * 75000)
        alpha = np.clip((gate - 2.0) / 4.0, 0.0, 1.0)
        alpha = alpha * alpha * (3.0 - 2.0 * alpha)
        wide = smooth * (1.0 - alpha[..., None]) + alpha[..., None] * bright
    else:
        alpha = np.clip((level - 3) / 4, 0, 1)
        wide = smooth * (1.0 - alpha[..., None]) + alpha[..., None] * w
    out = wide @ np.float32(inv.T)
    im = encoded(out, ev, scatter, film)
    return im, out


def to_img(a):
    return Image.fromarray(np.uint8(np.clip(a * 255 + 0.5, 0, 255)))


def process(args):
    mi.set_variant("cuda_ad_spectral")
    name = args.name
    meta = json.loads((folder / f"{name}.json").read_text())
    n = meta["blocks"]
    d = np.load(folder / f"{name}-mean.npy")
    h, w = d.shape[:2]
    den = mi.OptixDenoiser(input_size=mi.ScalarVector2u(w, h))
    m = {
        "blocks": n,
        "ev": args.ev,
        "wb": args.wb,
        "scatter": args.scatter,
        "hdr": args.hdr,
        "film": args.film,
        "space": args.space,
    }
    x = d
    if n > 2 and meta.get("passes") and not args.keep:
        x, m["suppressed_fraction"] = suppress(name, range(n), d)
        m["relative_signed_Y_change"] = float(((x - d) @ XYZ[1]).sum() / (d @ XYZ[1]).sum())
    dest = name + args.suffix

    def develop(v, hdr=args.hdr):
        return finish(v, den, args.wb, args.ev, args.scatter, hdr, args.film, args.space)

    def encode(v, s=args.scatter):
        return encoded(v, args.ev, s, args.film)

    im, r = develop(x)
    save(dest + "-photo", to_img(im))
    np.save(folder / f"{dest}-display-linear.npy", r)
    if args.compare:
        save(dest + "-unsmoothed", to_img(encode(d @ np.float32(adapt(args.wb).T))))
        save(dest + "-noclip", to_img(develop(d)[0]))
        save(dest + "-noscatter", to_img(encode(r, 0)))
        halved = [np.load(folder / f"{name}-{v}.npy") for v in ["a", "b"]]

        def metric(a, b):
            return float(255 * np.mean(np.abs(a - b)))

        t = np.float32(adapt(args.wb).T)
        m["split_abs_code_raw"] = metric(*(encode(v @ t) for v in halved))
        m["split_abs_code_optix"] = metric(*(develop(v)[0] for v in halved))
        if args.hdr:
            save(dest + "-limited", to_img(develop(d, False)[0]))
            m["split_abs_code_limited"] = metric(*(develop(v, False)[0] for v in halved))
        if n > 4 and meta.get("passes") and not args.keep:
            processed = [suppress(name, range(i, n, 2), v)[0] for i, v in enumerate(halved)]
            m["split_abs_code_both"] = metric(*(develop(v)[0] for v in processed))
    print(m, flush=True)
    (folder / f"{dest}-develop.json").write_text(json.dumps(m, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--wb", type=float, default=3400)
    p.add_argument("--ev", type=float, default=0.15)
    p.add_argument("--scatter", type=float, default=0.0022)
    p.add_argument("--compare", action="store_true")
    p.add_argument("--keep", action="store_true")
    p.add_argument("--hdr", action="store_true")
    p.add_argument("--film", action="store_true")
    p.add_argument("--suffix", default="")
    p.add_argument("--space", choices=["wide", "xyz"], default="wide")
    process(p.parse_args())
