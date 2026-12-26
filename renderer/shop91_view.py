"""Display the signed linear estimates separately from OptiX previews."""

from shop90_view import mi, display, encode, np, gaussian_filter, Image, root, json
import sys

out = root / "output91-night"


def save(file, x):
    im = Image.fromarray(encode(np.maximum(x, 0), 1))
    im.save(out / (file + ".png"))
    im.resize((800, 450)).save(out / (file + "-small.png"))


def develop(name, exposure):
    p = root / f"output91-{name}"
    profile = json.loads((p / "profile.json").read_text())
    assert profile["artisan"] and profile["passes"] == 4
    samples = np.stack([np.load(p / f"pass-{i}.npy") for i in range(9101, 9105)])
    assert samples.shape == (4, 1080, 1920, 3) and np.isfinite(samples).all()
    raw = samples.mean(0)
    mi.Bitmap(raw).write(str(out / (name + ".exr")))
    save(name + "-raw", display(np.maximum(raw, 0) * exposure))
    denoiser = mi.OptixDenoiser(input_size=mi.ScalarVector2u(1920, 1080))

    def denoise(x):
        return (
            np.maximum(np.asarray(denoiser(mi.Bitmap(np.maximum(x, 0) * exposure))), 0)
            / exposure
        )

    def robust(batch):
        # Exclude an isolated positive spike; keep each RGB triplet together.
        peaks = batch.max(-1)
        ranked = np.sort(peaks, axis=0)
        reject = ranked[-1] > 4 * np.maximum(ranked[-2], 1e-6)
        highest = np.take_along_axis(batch, peaks.argmax(0)[None, :, :, None], axis=0)[
            0
        ]
        return np.where(
            reject[:, :, None],
            (batch.sum(0) - highest) / (len(batch) - 1),
            batch.mean(0),
        )

    a, b = samples[:2].mean(0), samples[2:].mean(0)
    mask = (b.max(2) > 0.00001) & (b.max(2) < 0.002)

    def rmse(x):
        return float(np.sqrt(np.mean(((x - b)[mask]) ** 2)))

    check = denoise(a)
    stats = {
        "raw_half": rmse(a),
        "optix_half": rmse(check),
        "mask": float(mask.mean()),
        "seconds": sum(profile["render_s"]),
        "spp": profile["spp"] * 4,
    }
    ref = samples[3]
    valid = (ref.max(2) > 1e-5) & (ref.max(2) < 0.002)
    for label, data in [("mean3", samples[:3].mean(0)), ("trim3", robust(samples[:3]))]:
        stats[label] = float(np.sqrt(np.mean(((data - ref)[valid]) ** 2)))
    print(name, stats, flush=True)
    (out / (name + "-stats.json")).write_text(json.dumps(stats, indent=2))
    save(name + "-optix", display(denoise(raw) * exposure))
    x = np.maximum(robust(samples), 0) * exposure
    save(name, display(x))
    glow = 0.945 * x
    for weight, sigma in [(0.028, 4), (0.017, 15), (0.01, 50)]:
        glow += weight * gaussian_filter(x, (sigma, sigma, 0), mode="constant")
    save(name + "-glow", display(glow))
    if name == "night":
        crop = np.maximum(raw[50:303, 654:1266], 0)
        Image.fromarray(encode(display(crop * 46), 1)).save(out / "tube.png")


if __name__ == "__main__":
    for name, scale in [("night", 1550), ("liquid", 950), ("room", 950)]:
        if len(sys.argv) == 1 or name in sys.argv:
            develop(name, scale)
    controls = [
        root / f"output91-{name}" / "pass-9101.npy"
        for name in ("control", "bend", "ends")
    ]
    button = ""
    if all(f.exists() for f in controls):
        crops = [
            display(np.maximum(np.load(f)[50:303, 654:1266], 0) * 46) for f in controls
        ]
        Image.fromarray(encode(np.vstack(crops), 1)).save(out / "compare.png")
        button = """<button onclick="v.src='compare.png'">上から基準・曲げ・曲げ＋減光</button>"""
    (out / "viewer.html").write_text(
        """<!doctype html><meta charset=utf-8><title>91 | OPEN</title>
<style>body{text-align:center;background:#141415;color:#eee;font:16px system-ui}button,a,select{background:#393737;color:white;border:none;padding:9px;margin:4px}img{max-width:100%;max-height:83vh}</style>
<select id="scene" onchange="show()"><option value="night">屋外</option><option value="liquid">ガラスと液体</option><option value="room">店内</option></select>
<select id="mode" onchange="show()"><option value="">孤立点抑制</option><option value="-optix">OptiX</option><option value="-raw">単純平均</option><option value="-glow">孤立点抑制＋仮想散乱</option></select>
<button onclick="v.src='tube.png'">低露出の管</button>CONTROLS<button onclick="show()">全景へ</button><a id="exr" href="night.exr">線形EXR</a><p><img id="v" src="night.png"></p><script>function show(){v.src=scene.value+mode.value+'.png';exr.href=scene.value+'.exr'}</script>""",
        encoding="utf8",
    )
