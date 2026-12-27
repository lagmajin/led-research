"""Signed path differences are saved before any display processing."""

from day144 import prepare, out, np, mi
from day141_render import frame
from PIL import Image
import time

sc, update = prepare("black", False)
update(9, 16)
frame(sc, "black_9_16", out, time.perf_counter())


def raw(k):
    return np.load(out / (k + "_9_16.npy"))


delta = raw("base") - raw("black")
np.save(out / "facade.npy", delta)
err = raw("base") - raw("solar") - raw("sky")
print(
    "mean Y facade, base, absolute closure",
    delta[:, :, 1].mean(),
    raw("base")[:, :, 1].mean(),
    abs(err[:, :, 1]).mean(),
)
denoise = mi.OptixDenoiser(input_size=(1920, 1080))
filtered = np.array(denoise(mi.TensorXf(np.maximum(delta, 0))))
rgb = filtered @ np.array(
    [[3.2406, -0.9689, 0.0557], [-1.5372, 1.8758, -0.204], [-0.4986, 0.0415, 1.057]]
)
x = np.maximum(110 * rgb, 0)
x = x / (1 + x)
Image.fromarray(
    np.uint8(255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055))
).save(out / "facade_9_16.png")
