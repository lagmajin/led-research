"""Process equal-seed linear passes; see simulation/104-close."""

from view92 import np, Image, encode, root, json, show
from design98 import adapt
from psf104 import camera, filters

out = root / "output104"
out.mkdir(exist_ok=True)
weights = np.array([0.2126, 0.7152, 0.0722], dtype="f")
kernels = list(filters(1080, 1920))
summary = {}


def save(name, img):
    im = Image.fromarray(encode(show(adapt(img)), 1))
    im.save(out / (name + ".png"), compress_level=2)
    im.resize((720, 405), Image.Resampling.LANCZOS).save(out / (name + "-small.png"))


def gram(x):
    a = x.astype(float)
    return (a @ a.T / a.shape[1]).tolist()


def group(tags, mask, seed, n):
    ref = None
    for tag, path in tags.items():
        frames = []
        acc = np.zeros((1080, 1920, 3))
        for i in range(n):
            a = np.load(root / f"output{path}/pass-{seed + i}.npy")
            assert a.shape == acc.shape and np.isfinite(a).all()
            frames.append(a[mask] @ weights)
            acc += a
            if i + 1 not in (8, n):
                continue
            key = tag + str(32 * (i + 1))
            print(key, flush=True)
            img = acc / (i + 1)
            y = np.stack(frames)
            if ref is None:
                ref = []
            if tag == next(iter(tags)):
                ref = frames.copy()
            diff = y - np.stack(ref[: i + 1])
            data = summary[key] = dict(
                pixels=int(mask.sum()), gram=gram(y), delta=gram(diff)
            )
            for suffix, p in zip(["raw", "core", "full"], [img, *camera(img, kernels)]):
                save(key + "-" + suffix, p)
                lum = p[mask] @ weights
                data[suffix] = [
                    float(lum.mean()),
                    *np.percentile(lum, [99, 99.9]).tolist(),
                ]
            if i + 1 == n and tag != next(iter(tags)):
                # Signed linear difference around gray, +/- .001 luminance.
                d = np.zeros(mask.shape)
                d[mask] = diff.mean(0)
                Image.fromarray(np.clip(128 + 127000 * d, 0, 255).astype("uint8")).save(
                    out / (key + "-diff.png")
                )
            (out / "data.json").write_text(json.dumps(summary, indent=1))


group(
    {"base": "103-off", "old": "103-on", "wood": "104-wood"},
    np.load(root / "output103-probe-off/top.npy"),
    231001,
    8,
)
group(
    {"plain": "104-off", "glass": "104-on"},
    np.load(root / "output104-probe/glass.npy"),
    241001,
    16,
)
(out / "index.html").write_bytes((root / "compare104.html").read_bytes())
