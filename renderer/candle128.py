"""Spectral tabletop study in metres. Call with --preview first; all displays derived from HDR."""

import argparse, json, time
import numpy as np
from office_realistic import mi

mi.set_variant("cuda_ad_spectral")
import office_light
import flame128 as flame
from flame128_table import ref, folder
from study128_display import display, save
from study128_materials import T, model, matref, box, lathe, matte, coated, rgb


def illumination(temp, luminance):
    # Photometric output per m² of the window, no claim of sky calibration.
    p = ref["planck"](ref["W"], temp)
    p = p * (luminance / ref["xyz"](p)[1])
    return dict(
        type="area",
        radiance=dict(
            type="regular", wavelength_min=360.0, wavelength_max=830.0, values=",".join(map(str, p))
        ),
    )


def candle(
    s,
    x,
    y,
    z=0.0,
    height=0.113,
    scale=1.0,
    lit=True,
    source="volume",
    wax_mode="volume",
    tilt=0.0,
    melt=False,
    opacity=680.0,
    asymmetry=0.30,
    bent=False,
    source_scale=1.0,
):
    top = model(
        s, "brass_candleholders", ["brass_candleholders_01"], (x, y, z), scale=scale, kind="metal"
    )
    wax = coated([0.80, 0.67, 0.435], 0.19)
    profile = [
        (0.0, 0.0),
        (0.009, 0.0),
        (0.0095, 0.007),
        (0.0096, 0.012),
        (0.0095, height - 0.029),
        (0.0093, height - 0.011),
        (0.0092, height - 0.002),
        (0.0087, height + 0.0008),
        (0.0076, height + 0.0012),
        (0.0069, height),
        (0.0061, height - 0.0019),
        (0.004, height - 0.0023),
        (0.0, height - 0.0024),
    ]
    if melt:
        profile = profile[:5] + [
            (0.00951 - 0.00037 * m * m, height - 0.026 + 0.024 * m) for m in np.linspace(0, 1, 65)
        ]
        profile.extend(
            [
                (0.00908, height - 0.001),
                (0.00889, height - 0.00022),
                (0.00845, height + 0.00035),
                (0.00787, height + 0.00041),
                (0.00725, height + 0.00016),
                (0.00685, height - 0.00046),
                (0.00649, height - 0.00138),
                (0.00614, height - 0.00192),
                (0.0055, height - 0.00201),
                (0.004, height - 0.00201),
                (0, height - 0.00201),
            ]
        )
    taper = lathe(
        s,
        "taper",
        [(r * scale, h) for r, h in profile],
        [x, y, top - 0.003],
        wax,
        warp=0.013,
        segments=224 if melt else 96,
        melt=height if melt else None,
    )
    if wax_mode != "solid":
        taper["bsdf"] = (
            dict(type="null")
            if wax_mode == "volume"
            else dict(type="roughdielectric", int_ior=1.473, ext_ior=1.0, alpha=0.12, distribution="ggx")
        )
        taper["interior"] = dict(
            type="homogeneous",
            sigma_t=opacity,
            albedo=dict(
                type="regular",
                wavelength_min=360.0,
                wavelength_max=830.0,
                values="0.62,0.70,0.88,0.94,0.955,0.96",
            ),
            phase=dict(type="hg", g=asymmetry),
        )
    h = top + height - 0.005
    if wax_mode == "solid":
        lathe(
            s,
            "pool",
            [(0, -0.0001), (0.006 * scale, 0), (0.005 * scale, 0.0002), (0, 0.00015)],
            [x, y, h - 0.0001],
            coated([0.465, 0.291, 0.12], 0.036),
        )
    if not lit or source in ("point", "point-zoned"):
        transform = T.translate([x, y, h + 0.0002]) @ T.rotate([0, 1, 0], tilt)
        black = matte([0.0, 0.0, 0.0])
        if bent:
            from bent128 import wick

            points = wick["NODES"][:, :3].tolist()
            for i, r in enumerate(wick["RADII"]):
                for j in (i, i + 1):
                    s["ember" + str(len(s))] = dict(
                        type="sphere", center=points[j], radius=float(r), bsdf=black, to_world=transform
                    )
                s["stem" + str(i)] = dict(
                    type="cylinder",
                    p0=points[i],
                    p1=points[i + 1],
                    radius=float(r),
                    bsdf=black,
                    to_world=transform,
                )
        else:
            s["wick"] = dict(
                type="cylinder",
                p0=[0, 0, 0],
                p1=[0, 0, 0.0069],
                radius=0.00083,
                bsdf=black,
                to_world=transform,
            )
    elif melt:
        s["wick_foot"] = dict(
            type="cylinder",
            p0=[x, y, h],
            p1=[x, y, h + 0.00017],
            radius=0.00083,
            bsdf=matte([0.015, 0.01, 0.008]),
        )
    if lit:
        if source in ("point", "point-zoned"):
            wave = ref["W"]
            p = ref["planck"](wave, 1930.0)
            p *= (1.19983773 if bent else 1.19824412 if source == "point-zoned" else 1.26850657) / ref[
                "xyz"
            ](p)[1]
            center = transform @ mi.ScalarPoint3f(0.0, 0.0, 0.016)
            s["point"] = dict(
                type="point",
                position=center,
                intensity=dict(
                    type="regular",
                    wavelength_min=360.0,
                    wavelength_max=830.0,
                    values=",".join(map(str, p)),
                ),
            )
        else:
            s["burner_" + str(len(s))] = flame.flame([x, y, h + 0.0002], tilt=tilt, size=source_scale)
    return h


def book(s, n, loc, angle=0, standing=False, scale=1.0):
    label = "book_encyclopedia_set_01"
    return model(
        s,
        label,
        [f"{label}_book{n:02d}_{j}" for j in [1, 2]],
        loc,
        angle,
        scale,
        pose="standing" if standing else "flatbook",
    )


def tea(s, part, x, y, z=0.0, angle=0, scale=1.0, seat=True, refined=False, finish=False):
    from study128_contact import offset

    m = lambda pieces, h: model(
        s,
        "tea_set_01",
        ["tea_set_01_" + key for key in pieces],
        [x, y, h],
        angle,
        scale,
        kind="metal" if finish else "glaze",
        refined=refined,
    )
    if part == "cup":
        m(["saucer_circular_03"], z)
        h = (offset("cup_small_01", refined) if seat else 0.0032) * scale
        m(["cup_small_01"], z + h)
        liquid = dict(
            type="roughplastic",
            alpha=0.014,
            distribution="ggx",
            int_ior=1.334,
            diffuse_reflectance=rgb([0.060, 0.017, 0.004]),
        )
        p = [x, y, z + h + 0.0528 * scale]
        if finish:
            # Linearized axisymmetric Young-Laplace solution, still water proxy.
            # Join inside the ceramic wall. This is a surface reflection model.
            r = np.linspace(0.0451 * scale, 0.0, 66)
            rise = 0.00078 * np.i0(r / 0.0027) / np.i0(0.0445 * scale / 0.0027)
            lathe(
                s, "tea", [(0.0, -0.001), (r[0], -0.001)] + list(zip(r, rise)), p, liquid, segments=160
            )
        else:
            s["tea_" + str(len(s))] = dict(
                type="disk", to_world=T.translate(p) @ T.scale(0.046 * scale), bsdf=liquid
            )
    elif part == "bread":
        m(["plate_large_circular_03"], z)
        h = offset("croissant", refined) * scale if seat else 0.004
        model(
            s,
            "croissant",
            ["croissant"],
            [x, y, z + h],
            angle - 7,
            0.71 * scale,
            kind="generic",
            refined=refined,
        )
    elif part == "pot":
        m(["teapot_01", "teapot_01_lid"], z)
    elif part == "sugar":
        m(["sugar_cup_01", "sugar_cup_01_lid"], z)


def surroundings(s, day, detail):
    wood = matref(s, "american_walnut_veneer") if detail else matte([0.15, 0.075, 0.033])
    wall = matref(s, "clay_plaster") if detail else matte([0.29, 0.23, 0.16])
    dark = coated([0.03, 0.025, 0.02], 0.27)
    # Window facing into the room. No contribution if day == 0.
    box(s, [0, 0, -0.84], [4, 5, 0.10], wood, tile=1.6)
    box(s, [0, 0, 2.17], [4, 5, 0.10], wall, tile=2.0)
    for pos, size in [
        ([0, -1.74, 0.64], [4, 0.1, 3]),
        ([0, 1.57, 0.64], [4, 0.1, 3]),
        ([1.81, 0, 0.64], [0.1, 4, 3]),
        ([-1.64, 0, 0.64], [0.1, 4, 3]),
    ]:
        box(s, pos, size, wall, tile=2.0)
    if day:
        s["window"] = dict(
            type="rectangle",
            to_world=T.look_at(origin=[-1.55, 0.21, 0.63], target=[0, 0.21, 0.63], up=[0, 0, 1])
            @ T.scale([0.74, 0.85, 1]),
            emitter=illumination(6500, day),
        )
        for y in (-0.52, -0.14, 0.24, 0.62, 0.96):
            box(s, [-1.5, y, 0.63], [0.072, 0.038, 1.74], dark, r=0.004)
        for z in (-0.22, 0.28, 0.87, 1.48):
            box(s, [-1.5, 0.21, z], [0.072, 1.55, 0.048], dark, r=0.005)
    if detail:
        for z in (-0.42, -0.08, 0.26, 0.60, 0.94, 1.28):
            box(s, [0.19, 1.36, z], [1.85, 0.30, 0.031], wood, r=0.004, tile=1.6, shift=(z, 0))
        for x in (-0.71, 0.18, 1.085):
            box(s, [x, 1.36, 0.43], [0.035, 0.30, 1.7], wood, r=0.004, tile=1.2)
        for j in range(8):
            book(
                s,
                1 + j,
                [-0.435 + j * 0.038, 1.295 + 0.015 * (j % 3), -0.0645],
                angle=(j % 5) - 3,
                standing=True,
                scale=0.98 + 0.02 * ((j + 1) % 4),
            )
        for j in range(10):
            book(
                s,
                20 - j,
                [0.25 + j * 0.039, 1.31 + 0.003 * (j % 4), 0.2755],
                angle=2 - (j % 4),
                standing=True,
                scale=0.98 + 0.02 * ((j + 1) % 4),
            )
        model(s, "ceramic_vase_02", ["ceramic_vase_02"], [0.51, 1.34, -0.0645], scale=0.90, kind="glaze")
        model(s, "ceramic_vase_02", ["ceramic_vase_02"], [-0.05, 1.34, 0.2755], scale=0.76, kind="glaze")


def dusk_window(s):
    """A second lighting condition for the tabletop, including out-of-focus practicals."""
    wood = matref(s, "american_walnut_veneer")

    def panel(pos, size, temp, lum):
        s["diffuser_" + str(len(s))] = dict(
            type="rectangle",
            to_world=T.look_at(origin=pos, target=[pos[0], 0, pos[2]], up=[0, 0, 1])
            @ T.scale([size[0] * 0.5, size[1] * 0.5, 1]),
            emitter=illumination(temp, lum),
        )

    # Small window above a sill and inset muntins. No sky image or background plate.
    panel([0.065, 1.140, 0.466], [0.374, 0.342], 7100.0, 235.0)
    box(s, [0.067, 1.114, 0.291], [0.42, 0.048, 0.024], wood, r=0.002)
    for x in (-0.123, -0.048, 0.085, 0.189, 0.252):
        box(s, [x, 1.116, 0.466], [0.011, 0.026, 0.35], wood, r=0.001)
    # Small warm sources on a curved length of wire. Each one is an emitter.
    lead = matte([0.045, 0.031, 0.017])
    previous = None
    for j, (x, z) in enumerate(
        [
            (-0.196, 0.438),
            (-0.156, 0.376),
            (-0.17, 0.342),
            (-0.118, 0.32),
            (-0.127, 0.306),
            (-0.14, 0.273),
            (-0.136, 0.222),
            (-0.15, 0.20),
        ]
    ):
        p = [x, 0.986 + 0.035 * np.sin(j * 1.3), z]
        s["lamp_" + str(j)] = dict(
            type="sphere",
            center=p,
            radius=0.0032,
            emitter=illumination(2130.0, 480.0 + 60.0 * np.cos(1.7 * j)),
        )
        if previous:
            s["lead_" + str(j)] = dict(type="cylinder", p0=previous, p1=p, radius=0.00056, bsdf=lead)
        previous = p


def panorama(s, name, yaw, lux):
    """Relative HDRI power, scaled to incident horizontal illuminance in the source RGB basis."""
    import hashlib
    from urllib.request import urlopen

    coefs = json.loads(
        (folder.parents[1] / "experiments/simulation/101-interior/measurements.json").read_bytes()
    )
    p = folder.parent / "output101" / (name + ".exr")
    if not p.exists():
        p.parent.mkdir(exist_ok=True)
        with urlopen(
            "https://dl.polyhaven.org/file/ph-assets/HDRIs/exr/4k/" + name + "_4k.exr", timeout=120
        ) as fd:
            b = fd.read()
        if hashlib.sha256(b).hexdigest() != coefs[name]["hash"]:
            raise ValueError(name)
        p.write_bytes(b)
    if hashlib.sha256(p.read_bytes()).hexdigest() != coefs[name]["hash"]:
        raise ValueError("Unexpected HDRI hash")
    img = mi.Bitmap(str(p)).convert(mi.Bitmap.PixelFormat.RGB, mi.Struct.Type.Float32, False)
    pixels = np.array(img)
    n = pixels.shape[0] // 2
    y = pixels[:n] @ np.array([0.2126729, 0.7151522, 0.0721750], np.float32)
    assert np.all(np.isfinite(pixels)) and y.min() >= 0
    theta = np.pi * np.arange(n + 1) / len(pixels)
    E = np.pi * np.dot(y.mean(axis=1, dtype=float), np.diff(np.sin(theta) ** 2))
    scale = lux / (E * 683 * ref["CIE"][:, 1].sum())
    print(name, "unscaled RGB cosine integral", E, "scale", scale, flush=True)
    s["environment"] = dict(
        type="envmap",
        bitmap=img,
        scale=scale,
        to_world=T.rotate([0, 0, 1], 180 + yaw) @ T.rotate([1, 0, 0], 90),
    )


def build(a):
    w = a.width
    s = dict(type="scene", integrator=dict(type="volpath", max_depth=a.depth, rr_depth=5))
    origin = [0.295, -1.047, 0.50]
    target = [-0.013, 0.005, 0.138]
    fov = 44.0
    film_width = 0.036
    opts = dict(
        lit=not a.off,
        source=a.source,
        wax_mode=a.wax,
        tilt=a.tilt,
        melt=a.melt,
        opacity=a.opacity,
        asymmetry=a.asymmetry,
        bent=a.bent,
        source_scale=a.source_scale,
    )
    if a.layout == "macro":
        h = candle(s, 0.0, 0.0, **opts)
        origin = [0.014, -0.308, h + 0.028]
        target = [0.004, 0, h + 0.0112]
        film_width = 0.0235
        fov = float(2 * np.degrees(np.arctan(film_width / (2 * 0.070))))
    if a.layout == "reading":
        origin = [0.116, -0.97, 0.415]
        target = [0.006, -0.012, 0.126]
        fov = 44.5
    if a.layout == "corner":
        origin = [0.29, -0.78, 0.328]
        target = [-0.016, -0.017, 0.130]
        fov = 49.0
    if a.layout == "cafe":
        origin = [0.264, -0.834, 0.360]
        target = [-0.008, -0.01, 0.119]
        fov = 47.6
    lens = dict(type="perspective")
    if a.aperture:
        focal = film_width / (2 * np.tan(np.deg2rad(fov / 2)))
        lens = dict(type="thinlens", aperture_radius=focal / (2 * a.aperture), focus_distance=a.focus)
    s["sensor"] = dict(
        **lens,
        fov=fov,
        fov_axis="x",
        to_world=T.look_at(origin=origin, target=target, up=[0, 0, 1]),
        film=dict(
            type="hdrfilm", width=w, height=w * 9 // 16, pixel_format="rgb", rfilter=dict(type="box")
        ),
    )
    if getattr(a, "sampler", "independent") != "independent":
        s["sensor"]["sampler"] = dict(type=a.sampler, sample_count=a.spp)
    if a.hdri:
        panorama(s, a.hdri, a.yaw, a.lux)
    else:
        surroundings(s, a.day, True)
    if a.dusk:
        dusk_window(s)
    box(
        s,
        [0, 0, -0.027],
        [0.93, 1.8, 0.054],
        matref(s, a.wood),
        angle=90,
        r=0.004,
        tile=1.5,
        shift=(0.14, 0.07),
    )
    if a.layout == "macro":
        return s
    if a.layout in ("corner", "cafe"):
        import study128_props as props

        if not a.hdri:
            props.plant(s)
        parts = dict(refined=a.refine, finish=a.finish)
        props.cloth(s, [-0.198, -0.15], -21, length=0.297, width=0.229, relaxed=a.relax)
        tea(s, "bread", -0.174, -0.152, 0.00268, angle=-11, **parts)
        props.crumbs(s, [-0.174, -0.152], -11, 0.00268, refined=a.refine, groups=a.relax)
        tea(s, "cup", 0.063, -0.088, angle=-46, **parts)
        tea(s, "pot", 0.165, 0.118, angle=-95, **parts)
        props.spoon(s, [0.133, -0.143], 5)
        h = 0.0
        for j, angle, xx, yy in [(6, -7, -0.334, 0.14), (2, -15, -0.341, 0.139)]:
            h = book(s, j, [xx, yy, h], angle)
        model(
            s,
            "vintage_pocket_watch",
            [
                "vintage_pocket_watch_1",
                "vintage_pocket_watch_2",
                "vintage_pocket_watch_3",
                "vintage_pocket_watch_hour_hand",
                "vintage_pocket_watch_minute_hand",
                "vintage_pocket_watch_second_hand",
            ],
            [-0.298, 0.103, h],
            angle=24,
            kind="metal",
            pose="watch",
        )
        candle(s, -0.122, 0.097, height=0.085, **opts)
        return s
    if a.layout == "reading":
        import study128_props as props

        props.plant(s)
        props.cloth(s, [-0.166, -0.166], -12)
        tea(s, "bread", -0.139, -0.17, 0.00275, angle=-22)
        props.crumbs(s, [-0.139, -0.17], -22, 0.00275)
        tea(s, "cup", 0.104, -0.108, angle=-52)
        tea(s, "pot", 0.197, 0.080, angle=-103)
        props.spoon(s, [0.135, -0.20], -18)
        h = 0.0
        for j, angle, xx, yy in [
            (8, -11, -0.34, 0.076),
            (12, -17, -0.343, 0.071),
            (1, -6, -0.350, 0.058),
        ]:
            h = book(s, j, [xx, yy, h], angle)
        model(
            s,
            "vintage_pocket_watch",
            [
                "vintage_pocket_watch_1",
                "vintage_pocket_watch_2",
                "vintage_pocket_watch_3",
                "vintage_pocket_watch_hour_hand",
                "vintage_pocket_watch_minute_hand",
                "vintage_pocket_watch_second_hand",
            ],
            [-0.305, 0.037, h],
            angle=55,
            kind="metal",
            pose="watch",
        )
        candle(s, -0.158, 0.045, height=0.089, **opts)
        return s
    candle(s, -0.110, 0.050, **opts)
    tea(s, "pot", 0.183, 0.109, angle=-76)
    tea(s, "cup", 0.114, -0.082, angle=-64, seat=a.seat)
    tea(s, "bread", -0.096, -0.157, angle=-9, seat=a.seat)
    h = 0.0
    for j, angle in zip([1, 13, 3], [3, -6, -13]):
        h = book(s, j, [-0.331 + 0.005 * j / 10, 0.067 - 0.005 * j / 10, h], angle)
    model(
        s,
        "vintage_pocket_watch",
        [
            "vintage_pocket_watch_1",
            "vintage_pocket_watch_2",
            "vintage_pocket_watch_3",
            "vintage_pocket_watch_hour_hand",
            "vintage_pocket_watch_minute_hand",
            "vintage_pocket_watch_second_hand",
        ],
        [-0.303, 0.049, h],
        angle=22,
        kind="metal",
        pose="watch",
    )
    return s


def render(a, builder=build, **emitter_options):
    start = time.perf_counter()
    if not a.off and not a.source.startswith("point"):
        flame.register(model="soot" if a.source == "volume" else a.source, ch_scale=a.ch, bent=a.bent, **emitter_options)
    s = mi.load_dict(builder(a))
    office_light.prepare_scene(s)
    if a.sampler != "independent" and s.sensors()[0].sampler().sample_count() != a.spp:
        raise ValueError("Sampler rounded the requested spp. Choose a valid block size.")
    times = []
    setup = time.perf_counter() - start
    print(a.name, "setup", round(setup, 2), "s", flush=True)
    sums = [0.0, 0.0]
    for i in range(a.blocks):
        t = time.perf_counter()
        val = np.array(mi.render(s, seed=a.seed + i, spp=a.spp))
        times.append(time.perf_counter() - t)
        assert np.isfinite(val).all()
        sums[i % 2] += val.astype(float)
        if a.passes:
            np.save(folder / f"{a.name}-pass-{i:03d}.npy", val)
        if i == 0 or i == a.blocks - 1 or (i + 1) % 8 == 0:
            print(
                a.name,
                i + 1,
                "/",
                a.blocks,
                "%.2fs" % sum(times),
                np.percentile(val, [10, 50, 90, 99, 100]),
                flush=True,
            )
            save(a.name, display(np.float32(sum(sums) / (i + 1)), ev=a.ev, white=a.white))
    for suffix, im in [
        ("a", sums[0] / ((a.blocks + 1) // 2)),
        ("b", sums[1] / max(1, a.blocks // 2)),
        ("mean", sum(sums) / a.blocks),
    ]:
        np.save(folder / f"{a.name}-{suffix}.npy", np.float32(im))
    (folder / (a.name + ".json")).write_text(
        json.dumps(dict(**vars(a), setup=setup, seconds=times), indent=2)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="candle")
    p.add_argument(
        "--layout", choices=["study", "reading", "macro", "corner", "cafe"], default="reading"
    )
    p.add_argument(
        "--source", choices=["point", "point-zoned", "volume", "zoned", "narrow"], default="volume"
    )
    p.add_argument("--wax", choices=["solid", "volume", "refractive"], default="volume")
    p.add_argument("--melt", action="store_true")
    p.add_argument(
        "--refine", action="store_true", help="Café or corner: smooth ceramic and pastry edges."
    )
    p.add_argument(
        "--finish",
        action="store_true",
        help="Café or corner: metallic and roughness maps, plus meniscus.",
    )
    p.add_argument("--relax", action="store_true", help="Café or corner: folds and clustered crumbs.")
    p.add_argument("--bent", action="store_true")
    p.add_argument(
        "--source-scale",
        type=float,
        default=1.0,
        help="Angular-intensity-preserving size control about the centre.",
    )
    p.add_argument(
        "--ch",
        type=float,
        default=1.0,
        help="Multiplier for the hypothetical CH* band, zoned model only.",
    )
    p.add_argument("--dusk", action="store_true")
    p.add_argument(
        "--seat", action="store_true", help="Use height tests even in the original study layout."
    )
    p.add_argument("--hdri", choices=["warm_bar", "warm_restaurant_night", "comfy_cafe"])
    p.add_argument("--yaw", type=float, default=-112.0)
    p.add_argument(
        "--lux", type=float, default=30.0, help="Incident sky illuminance target in source RGB integral."
    )
    p.add_argument("--tilt", type=float, default=0.0)
    p.add_argument("--opacity", type=float, default=680.0)
    p.add_argument("--asymmetry", type=float, default=0.30)
    p.add_argument("--off", action="store_true")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--spp", type=int, default=32)
    p.add_argument("--blocks", type=int, default=32)
    p.add_argument("--seed", type=int, default=12800)
    p.add_argument("--day", type=float, default=7.0)
    p.add_argument(
        "--wood",
        choices=["wood_table_worn", "american_walnut_veneer", "wood_table_001"],
        default="wood_table_001",
    )
    p.add_argument("--aperture", type=float, default=3.2)
    p.add_argument("--focus", type=float)
    p.add_argument("--ev", type=float, default=-0.5)
    p.add_argument("--white", type=float, default=3100.0)
    p.add_argument(
        "--depth", type=int, default=12, help="Use -1 to keep roulette without a hard cutoff."
    )
    p.add_argument(
        "--sampler",
        choices=["independent", "multijitter", "stratified", "ldsampler"],
        default="independent",
    )
    p.add_argument("--passes", action="store_true")
    p.add_argument("--preview", action="store_true")
    a = p.parse_args()
    if a.focus is None:
        a.focus = {"reading": 1.02, "study": 1.112, "macro": 0.3085, "corner": 0.834, "cafe": 0.894}[
            a.layout
        ]
    if a.preview:
        a.width = 800
        a.blocks = 2
        if a.name == "candle":
            a.name = "preview"
    if a.blocks < 2 or a.blocks % 2 or a.spp < 1 or a.width < 16 or a.width % 16:
        p.error("Use an even number of blocks >= 2, positive spp and width divisible by 16.")
    if not (
        0 <= a.ch <= 100
        and a.opacity > 0
        and -0.99 < a.asymmetry < 0.99
        and a.aperture >= 0
        and a.focus > 0
        and a.day >= 0
        and a.lux >= 0
        and (a.depth > 0 or a.depth == -1)
    ):
        p.error("Non-physical shooting or medium parameters.")
    if not a.name or not all(ch.isalnum() or ch in "-_" for ch in a.name):
        p.error("Use a simple capture name without a path.")
    if a.bent and a.source not in ("zoned", "point-zoned", "narrow"):
        p.error("--bent requires --source zoned, narrow or point-zoned")
    if a.source == "point-zoned" and a.bent and a.ch != 0.22:
        p.error("The bent point proxy is calibrated for --ch .22.")
    if not 1.0 / 32 <= a.source_scale <= 1.0 or (
        a.source_scale != 1 and (a.off or a.source.startswith("point"))
    ):
        p.error("Use 1/32 to 1 with a finite source. Point and off do not have a source scale.")
    render(a)
