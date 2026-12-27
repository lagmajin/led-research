"""Same photometry, sensor and seed list as 127. The native, unmodified scene is rerendered."""

import time
import argparse
import json
import numpy as np
from PIL import Image
import oled127 as old
from oled127 import mi, office_light
import study128_materials as geo

out = geo.folder


def surfaces(scene, mode):
    if mode == "baseline":
        return
    for key in list(scene):
        if not key.startswith("box"):
            continue
        shape = scene[key]
        m = np.array(shape["to_world"].matrix, dtype=float)
        pos = m[:3, 3]
        size = np.linalg.norm(m[:3, :3], axis=0) * 2
        angle = np.rad2deg(np.arctan2(m[1, 0], m[0, 0]))
        j = int(key[3:])
        radius = 0.003 if j > 8 else 0.0
        if j in (33, 45, 46):
            radius = 0.006
        if j in (39, 40, 41):
            radius = 0.004
        if 47 <= j <= 50:
            radius = 0.00075
        tile = 1.5
        mat = shape["bsdf"]
        name = None
        if j == 34:
            name = "wood_table_001"
        if j in (3, 33) or 9 <= j <= 27:
            name = "american_walnut_veneer"
            tile = 1.0
        if 4 <= j <= 8:
            name = "clay_plaster"
            tile = 2.0
        if mode in ("texture", "normal", "polish", "finish") and name:
            col = np.array(mat["reflectance"]["value"])
            k = "m_" + name + "_" + mode
            if k not in scene:
                # Match the map's RGB mean in linear light to the old diffuse albedo.
                root = geo.source(name) / "textures"
                orig = next(root.glob(name + "_diff_*"))
                a = np.asarray(Image.open(orig).convert("RGB"), np.float32) / 255.0
                a = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
                avg = a.mean((0, 1), dtype=np.float64)
                d = a / avg - 1
                scale = min(1.0, float(np.min((0.98 / col - 1) / d.max((0, 1)))))
                matched = np.float32(col * (1 + scale * d))
                print(
                    name,
                    "mean RGB",
                    matched.mean((0, 1), dtype=float),
                    "variation gain",
                    scale,
                    flush=True,
                )
                path = geo.cache / (k + ".exr")
                mi.Bitmap(matched).write(str(path))
                if mode in ("texture", "normal"):
                    scene[k] = dict(type="diffuse", reflectance=geo.tex(path))
                    if mode == "normal":
                        normal = next(root.glob(name + "_nor_gl_*"))
                        scene[k] = dict(type="normalmap", normalmap=geo.tex(normal, True), bsdf=scene[k])
                else:
                    scene[k] = geo.material(name, normals=mode == "finish")
                    surface = scene[k]["bsdf"] if mode == "finish" else scene[k]
                    surface["base_color"] = geo.tex(path)
            mat = dict(type="ref", id=k)
        tmp = {}
        geo.box(
            tmp, pos, size, mat, angle=angle, r=radius, tile=tile, shift=(0.123 * j % 1, 0.254 * j % 1)
        )
        scene[key] = tmp["block_0"]


def render(args, mode):
    s = old.build("oled")
    surfaces(s, mode)
    s["sensor"]["film"].update(width=args.width, height=args.width * 9 // 16)
    sc = mi.load_dict(s)
    office_light.prepare_scene(sc)
    record = []
    sums = [0.0, 0.0]
    start = time.perf_counter()
    for i in range(args.blocks):
        t = time.perf_counter()
        val = np.array(mi.render(sc, spp=args.spp, seed=127 + i))
        record.append(time.perf_counter() - t)
        assert np.isfinite(val).all()
        sums[i % 2] += val.astype(np.float64)
        print(mode, i, round(record[-1], 2), "s", flush=True)
    print("total", time.perf_counter() - start)
    prefix = out / ("control-" + mode)
    for suffix, im in [("a", sums[0] * 2), ("b", sums[1] * 2), ("mean", sum(sums))]:
        np.save(str(prefix) + "-" + suffix + ".npy", np.float32(im / args.blocks))
    a = np.maximum(sum(sums) / args.blocks, 0) * 12000
    img = Image.fromarray(np.uint8(255 * (a / (1 + a)) ** (1 / 2.2)))
    img.save(str(prefix) + ".png")
    img.resize((720, 405)).save(str(prefix) + "-sm.png")
    prefix.with_suffix(".json").write_text(
        json.dumps(dict(spp=args.spp, blocks=args.blocks, seconds=record, first_seed=127))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--spp", type=int, default=128)
    p.add_argument("--blocks", type=int, default=8)
    p.add_argument(
        "modes", nargs="*", default=["baseline", "bevel", "texture", "normal", "polish", "finish"]
    )
    args = p.parse_args()
    assert args.blocks >= 2 and args.blocks % 2 == 0
    office_light.register(np.stack([old.data["profile"]] * 2), "oled", modulation=old.modulation)
    for mode in args.modes:
        render(args, mode)
