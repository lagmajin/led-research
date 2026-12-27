"""Mechanisms, not a realism classifier. Source split-half HDRs from oled128_control.py."""

import json
import cv2
import numpy as np
from PIL import Image
from study128_display import adapt, folder


def render_controls():
    out = {}
    masks = {
        "wall": (65, 215, 372, 552),
        "table": (1095, 1265, 845, 885),
        "box": (849, 977, 645, 828),
        "panel": (610, 688, 86, 99),
        "slats": (661, 883, 144, 535),
    }
    y = np.array([0.2126729, 0.7151522, 0.072175])

    def highpass(x):
        return x - cv2.GaussianBlur(x, (31, 31), 5)

    def diff(a, b):
        return np.sqrt(np.maximum(0, (a * b).mean()))

    for mode in ("baseline", "bevel", "texture", "normal", "polish", "finish"):
        path = folder / f"control-{mode}"
        a, b = [np.load(f"{path}-{s}.npy") for s in "ab"]
        img = (a + b) * 0.5
        if mode == "baseline":
            orig = folder.parent / "output127/oled.npy"
            if orig.exists():
                r = np.load(orig)
                print("127 repeat absolute max", np.max(abs(img - r)))
                assert np.max(abs(img - r)) < 1e-7
        YA, YB = a @ y, b @ y
        if mode == "baseline":
            OA, OB = YA, YB
        da, db = YA - OA, YB - OB
        regions = {}
        for reg, (x, X, t, T) in masks.items():
            roi = np.s_[t:T, x:X]
            u, v = YA[roi], YB[roi]
            mean = np.mean((u + v) * 0.5)
            A, B = highpass(u), highpass(v)
            regions[reg] = {
                "avg": float(mean),
                "fixed_pct": 100 * diff(A, B) / mean,
                "noise_pct": 100 * np.sqrt(np.mean(((A - B) * 0.5) ** 2)) / mean,
                "change_pct": 100 * diff(da[roi], db[roi]) / np.mean((OA[roi] + OB[roi]) * 0.5),
            }
        print(mode, "band RMS %, estimated noise %, change RMS % versus baseline")
        for k, v in regions.items():
            print(k, " ".join("%.4f" % v[i] for i in ("fixed_pct", "noise_pct", "change_pct")))
        matrix = np.float32(adapt(3500).T)
        alt = img @ matrix
        pre = np.maximum(img, 0) @ matrix
        q = 100 * np.mean(img[..., 2] < 0)

        # Equal exposure and old display function. Same WB either side of the clamp.
        def old(v):
            v = np.maximum(v * 12000.0, 0)
            return np.uint8(255 * (v / (1 + v)) ** (1 / 2.2))

        raw = old(img)
        before = old(pre)
        after = old(alt)
        for suffix, pixels in [("clip-first", before), ("wb", after)]:
            display = Image.fromarray(pixels)
            display.save(f"{path}-{suffix}.png")
            display.resize((800, 450), Image.Resampling.LANCZOS).save(f"{path}-{suffix}-sm.png")
        delta = np.abs(before.astype(int) - after)
        altered = 100 * (delta.max(2) >= 5).mean()
        result = {
            "regions": regions,
            "negative_blue_percent": q,
            "raw_blue_zeros_percent": 100 * (raw[:, :, 2] == 0).mean(),
            "wb_blue_zeros_percent": 100 * (after[:, :, 2] == 0).mean(),
            "blue_zero_before_wb_percent": 100 * (before[:, :, 2] == 0).mean(),
            "changed_5_code_percent": altered,
            "max_channel_error": int(delta.max()),
            "seconds": sum(json.loads(path.with_suffix(".json").read_text())["seconds"]),
        }
        print({k: round(float(v), 4) for k, v in result.items() if k != "regions"})
        out[mode] = result
    (folder / "control-metrics.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    render_controls()
