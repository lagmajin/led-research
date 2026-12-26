"""Display-only neural estimate and independent sample checks."""

from shop90_view import mi, root, Image, encode, display, gaussian_filter, np, json
import time, cv2

p = root / "output92-final"


def save(name, x):
    im = Image.fromarray(encode(np.clip(x, 0, 1), 1))
    im.save(p / (name + ".png"))
    im.resize((800, 450)).save(p / (name + "-small.png"))


def show(x):
    # Highlight shoulder that retains differences across the opal globe.
    x = np.maximum(x * 925.0, 0)
    peak = x.max(2, keepdims=True)
    chroma = x / (peak + 1e-9)
    shoulder = np.log1p(peak * 2.1)
    white = peak / (peak + 42)
    return shoulder / (1.32 + shoulder) * (chroma * (1 - white) + white)


def develop():
    costs = np.array(json.loads((p / "bench.json").read_text()))
    stack = np.stack([np.load(p / f"bench-{k}.npy") for k in range(8)])
    assert stack.shape == (8, 1080, 1920, 3) and np.isfinite(stack).all()
    raw = stack.mean(0)
    mi.Bitmap(raw).write(str(p / "room.exr"))
    save("reference", show(raw))

    def smooth(x):
        return cv2.bilateralFilter(show(x), 5, 0.08, 1.2)

    den = mi.OptixDenoiser(input_size=mi.ScalarVector2u(1920, 1080))

    def ai(x):
        return np.asarray(den(mi.Bitmap(np.maximum(x, 0) * 925.0))).copy() / 925.0

    # First four passes are independent of the last four. Test both exposure regimes.
    ref = stack[4:].mean(0)
    lit = ref.max(2) > 0.006
    scores = {}

    def score(x):
        diff = (x - ref) ** 2
        return [float(np.sqrt(diff[m].mean())) for m in (~lit, lit)] + [
            float(np.sqrt(((show(x) - show(ref)) ** 2).mean()))
        ]

    for n in [1, 2, 4]:
        x = stack[:n].mean(0)
        start = time.perf_counter()
        y = ai(x)
        dt = time.perf_counter() - start
        scores[str(n * 128)] = {"raw": score(x), "neural": score(y), "seconds": dt}
        scores[str(n * 128)]["combined_display_rmse"] = float(
            np.sqrt(np.mean((smooth(y) - show(ref)) ** 2))
        )
        scores[str(n * 128)]["bilateral_display_rmse"] = float(
            np.sqrt(np.mean((smooth(x) - show(ref)) ** 2))
        )
        if n == 2:
            save("fast", smooth(y))
            save("preview", show(y))
            save("preview-raw", show(x))
    start = time.perf_counter()
    full = ai(raw)
    scores["warm_seconds"] = time.perf_counter() - start
    scores["time_by_chunk"] = {
        int(b): float(costs[costs[:, 0] == b, 1].sum()) for b in (16, 128)
    }
    scores["half_mean"] = {
        int(b): float(stack[costs[:, 0] == b].mean()) for b in (16, 128)
    }
    scores["bright_pixels"] = int(lit.sum())
    print(scores, flush=True)
    (p / "metrics.json").write_text(json.dumps(scores, indent=2))
    save("clean", smooth(full))
    save("neural", show(full))
    save(
        "glow",
        show(
            0.983 * full
            + 0.012 * gaussian_filter(full, (5, 5, 0))
            + 0.005 * gaussian_filter(full, (23, 23, 0))
        ),
    )
    save("globe", display(np.maximum(raw, 0) * 28))
    lp = root / "output92-lens"
    if (lp / "pass-94002.npy").exists():
        lens = (np.load(lp / "pass-94001.npy") + np.load(lp / "pass-94002.npy")) / 2
        save("lens", show(ai(lens)))
    (p / "viewer.html").write_text(
        """<!doctype html><meta charset=utf-8><title>92 | 光源と反射</title>
<style>body{background:#141415;color:#eee;text-align:center;font:16px system-ui}select,a{background:#393737;color:white;padding:8px;border:0}img{max-width:100%;max-height:85vh}</style>
<select onchange="v.src=this.value+'.png'"><option value="clean">1024 spp + OptiX + bilateral</option><option value="fast">256 spp + OptiX + bilateral</option><option value="neural">1024 spp + OptiX</option><option value="reference">1024 spp 物理</option><option value="globe">低露出</option><option value="preview-raw">256 spp 物理</option><option value="preview">256 spp + OptiX</option><option value="glow">1024 spp + OptiX + 仮想散乱</option><option value="lens">256 spp + OptiX + 薄レンズ</option></select>
<a href="room.exr">線形EXR</a><p><img id="v" src="clean.png"></p>露出とハイライト圧縮は表示用。EXRにはノイズ除去も散乱処理も含めていません。""",
        encoding="utf8",
    )


if __name__ == "__main__":
    develop()
