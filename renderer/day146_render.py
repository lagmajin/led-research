from day146 import m, mi, np, d, limb, out, prepare
from day145 import source, disk
import time
from PIL import Image


def render(sc, update, day, h, name):
    start = time.perf_counter()
    update(h, day)
    sun = mi.traverse(next(e for e in sc.emitters() if e.id() == "sun"))
    diffuse, beam, w = source(day, h)
    if name == "sync":
        sky = mi.traverse(next(e for e in sc.emitters() if e.id() == "sky").nested)
        A, B = 0.25 * m.minutes(day, h)[3] + 0.75 * m.minutes(day, h)[4]
        sky["radiance.values"] = mi.Float(diffuse * A / (m.old.W @ diffuse) / np.pi)
        sky.update()
        beam = beam * B / (m.old.W @ beam)
    total = 0
    for i, (v, L) in enumerate(zip(disk(w, 48), limb(48))):
        sun["irradiance.values"] = mi.Float(np.maximum(1e-16, beam * L))
        sun["to_world"] = d.T.look_at(origin=[0, 0, 0], target=(-v).tolist(), up=[0, 0, 1])
        sun.update()
        total += np.array(mi.render(sc, seed=14500 + i, spp=12))
    xyz = total / 48
    assert xyz.shape == (1080, 1920, 3) and np.isfinite(xyz).all()
    name += f"_{day}_{round(h * 10)}"
    np.save(out / (name + ".npy"), xyz)
    denoise = mi.OptixDenoiser(input_size=(1920, 1080))
    rgb = np.array(denoise(mi.TensorXf(xyz))) @ np.array(
        [[3.2406, -0.9689, 0.0557], [-1.5372, 1.8758, -0.204], [-0.4986, 0.0415, 1.057]]
    )
    x = np.maximum(110 * rgb, 0)
    x = x / (1 + x)
    Image.fromarray(
        np.uint8(255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055))
    ).save(out / (name + ".png"))
    print(name, time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    if not (out.parent / "output145/disk_13_159.png").exists():
        import day145_render as prior

        sc, u = m.prepare(False)
        prior.render(sc, u, 13, 15.9, 3)
        del sc, u
    for width, label in [(0, "sync"), (0, "limb"), (-5, "thin"), (5, "wide")]:
        sc, u = prepare(width)
        for day, h in [(17, 15.8), (11, 16), (13, 15.9), (9, 16)]:
            render(sc, u, day, h, label)
        del sc, u
