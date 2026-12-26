"""Shift-invariant camera PSFs for scene-linear RGB. Units: nm and micrometres."""

import numpy as np


def kernels(f_number=16, blades=6, sensor_mm=36, width=1920, scatter=0.003):
    # Diameter across flats = 320 pupil samples. A regular polygon is centrosymmetric
    # for even blade count. Each FFT bin is (320 / 4096) lambda N on the sensor.
    assert blades >= 4 and blades % 2 == 0 and 0 <= scatter <= 1 and f_number > 0
    n = 4096
    d = 320
    x = (np.arange(400) - 199.5) / d
    pupil = np.ones((400, 400), bool)
    for angle in np.arange(blades) * 2 * np.pi / blades:
        pupil &= x * np.cos(angle) + x[:, None] * np.sin(angle) <= 0.5
    power = np.abs(np.fft.rfft2(pupil.astype("f"), s=(n, n), axes=(0, 1))) ** 2
    power = np.ascontiguousarray(power, dtype=float)
    power[:, 1:-1] *= 2
    unit = d / n * f_number / (sensor_mm * 1e6 / width)
    axis = np.abs(np.fft.fftfreq(n) * n)

    def channel(wave):
        # Triangular overlap of two pixel footprints for a piecewise constant input.
        r = 40
        pos = axis * unit * wave

        # Bin the FFT one axis at a time; avoid dense products with empty weights.
        def deposit(tab):
            z = pos[: len(tab)]
            lo = np.floor(z).astype(int)
            f = z - lo
            target = np.zeros((r + 2, tab.shape[1]))
            valid = lo <= r
            np.add.at(target, lo[valid], tab[valid] * (1 - f[valid, None]))
            np.add.at(target, lo[valid] + 1, tab[valid] * f[valid, None])
            target[1:] *= 0.5
            return target[:-1]

        w = deposit(deposit(power).T).T
        j = np.abs(np.arange(-r, r + 1))
        k = w[j[:, None], j]
        return k / k.sum()

    diff = np.stack(
        [0.5 * (channel(w - 20) + channel(w + 20)) for w in [610, 550, 460]], axis=-1
    )
    x = np.arange(-180, 181)
    h = (1 + (x * x + x[:, None] ** 2) / 12**2) ** -1.35
    h *= scatter / h.sum()
    h[180, 180] += 1 - scatter
    return diff, h


if __name__ == "__main__":
    from view92 import mi, root, Image, encode, show
    from design98 import adapt
    from interior101 import lum
    from scipy.signal import fftconvolve

    out = root / "output102"
    d, h = kernels()

    def convolve(a, k):
        return np.stack(
            [
                fftconvolve(
                    a[:, :, i],
                    (k if k.ndim == 2 else k[:, :, i]).astype("f"),
                    mode="same",
                )
                for i in range(3)
            ],
            axis=2,
        )

    for key, path in [
        ("shop", root / "output100-final/compare/fold.exr"),
        ("warm", out / "base.exr"),
    ]:
        a = np.array(mi.Bitmap(str(path)))
        scale = 0.00016 / np.median(lum(np.array(mi.Bitmap(str(out / "photo.exr")))))
        diff = convolve(a, d)
        for mode, v in [
            ("off", a),
            ("scatter", convolve(a, h)),
            ("star", diff),
            ("both", convolve(diff, h)),
        ]:
            y = show(adapt(v) if key == "shop" else v * scale)
            im = Image.fromarray(encode(y, 1))
            im.save(out / f"{key}-{mode}.png")
            if mode == "both":
                mi.Bitmap(v).write(str(out / f"{key}-both.exr"))
            box = (875, 103, 1195, 357) if key == "warm" else (551, 0, 871, 254)
            im.crop(box).save(out / f"{key}-{mode}-detail.png")
            print(key, mode, lum(v).mean(), flush=True)
    (out / "camera.html").write_text(
        """<!doctype html><meta charset=utf-8><title>102 Camera</title>
<style>body{background:#17191a;color:white;text-align:center;font:16px system-ui}button,select{font:inherit;border:none;background:#36383a;color:white;padding:.6em;margin:3px}button.on{background:#186358}img{display:block;max-width:100%;max-height:78vh;margin:1em auto}img.detail{width:640px;image-rendering:pixelated}</style>
<select id=scene><option value=shop>CG 店舗</option><option value=warm>Warm Bar＋CG</option></select>
<button>1 元画像</button><button>2 散乱</button><button>3 回折</button><button>4 両方</button>
<label><input type=checkbox id=zoom>光源拡大</label><img id=photo alt="カメラ比較">
<p>数字で切替・画像クリックで元画像と比較。F16 六枚羽根、散乱率0.3%の仮定。実写環境には撮影時の光学効果も含まれます。</p>
<script>let i=3,last=3;const b=document.querySelectorAll('button');function draw(){photo.src=scene.value+'-'+['off','scatter','star','both'][i]+(zoom.checked?'-detail':'')+'.png';photo.classList.toggle('detail',zoom.checked);b.forEach((v,k)=>v.classList.toggle('on',k===i));if(i)last=i}b.forEach((v,k)=>v.onclick=()=>{i=k;draw()});scene.onchange=zoom.onchange=draw;photo.onclick=()=>{i=i?0:last;draw()};onkeydown=e=>{if(/^[1-4]$/.test(e.key)){i=+e.key-1;draw()}};draw()</script>""",
        encoding="utf8",
    )
