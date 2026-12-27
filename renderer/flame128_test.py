"""Compare GPU evaluation, transmittance and sensor paths against separate references."""

import argparse
import json
from flame128 import mi, dr, ref, folder, R, H, register, flame, generate, LightField
import numpy as np
import office_light


def run(field):
    rng = np.random.default_rng(128)
    r = np.sqrt(rng.random(4096))
    phi = rng.random(len(r)) * 2 * np.pi
    b, v = r * np.cos(phi), r * np.sin(phi)
    a = rng.uniform(-np.pi / 2, np.pi / 2, len(r))
    x, z = np.cos(a), np.sin(a)
    p = mi.Point3f(-v * z * R, b * R, v * x * H)
    d = dr.normalize(mi.Vector3f(x * R, 0.0, z * H))
    raw = ref["trace"](b, v, a, 256, model=field.model)
    waves = np.array([400.0 if field.model == "soot" else 431.0, 500.0, 600.0, 700.0])
    sp = mi.Spectrum(*waves.tolist())
    M = np.array(field.emission(p, d, sp)).T
    E = ref["recover"](raw, waves)
    tr = np.array(field.transmission(p, d, sp)).T
    tref = raw[:, 3, None] ** (550.0 / waves)
    err = abs(M - E)
    print("L1 rel emission per band", err.sum(0) / E.sum(0))
    print("max / peak", err.max(0) / E.max(0))
    print("trans abs mean p99 max", abs(tr - tref).mean(), *np.percentile(abs(tr - tref), [99, 100]))
    if field.split:
        assert np.max(err.sum(0) / E.sum(0)) < 0.002
        assert np.max(err.max(0) / E.max(0)) < 0.006 and abs(tr - tref).max() < 0.001
    else:
        assert abs(tr - tref).max() > 0.25


def bent_run(field):
    from bent128 import verify, wick

    stats = verify(field.bend)
    p, d = wick["lines"]()
    w = np.array([431.0, 500.0, 600.0, 700.0])
    sp = mi.Spectrum(*w.tolist())
    E, T = wick["radiance"](ref, p, d, w, 256, model=field.model)
    # The field origin is at the ellipsoid centre. The CPU wick uses the base.
    q = mi.Point3f(np.float32(p + 0.009 * d - [[0.0], [0.0], [H]]))
    view = mi.Vector3f(np.float32(d))
    val = np.array(field.emission(q, view, sp)).T
    T2 = np.array(field.transmission(q, view, sp)).T
    diff = np.abs(val - E)
    mis = np.count_nonzero((T2[:, 0] == 0.0) != (T == 0.0))
    e = abs(T2 - T[:, None] ** (550.0 / w))
    print("bent complete path mismatches", mis, "trans abs max", e.max())
    print(
        "bent complete path L1 %, peak-normalized max %",
        100 * diff.sum(0) / E.sum(0),
        100 * diff.max(0) / E.max(0),
    )
    assert mis == 0 and e.max() < 0.002 and np.max(diff.sum(0) / E.sum(0)) < 0.01
    return dict(
        **stats,
        mismatches=int(mis),
        max_transmission_error=e.max(),
        relative_L1_percent=(100 * diff.sum(0) / E.sum(0)).tolist(),
    )


def camera(h=512, model="soot", tilt=0.0, target=None):
    T = mi.ScalarTransform4f
    w = h // 2
    # Camera sees 16x32 mm. One pixel covers (0.032/h)^2 m^2.
    pose = T.rotate([0, 1, 0], tilt)
    base = dict(
        type="scene",
        integrator=dict(type="volpath", max_depth=8, rr_depth=6),
        sensor=dict(
            type="orthographic",
            near_clip=0.001,
            to_world=pose
            @ T.look_at(origin=[0, -0.1, H], target=[0, 0, H], up=[0, 0, 1])
            @ T.scale(0.008),
            film=dict(type="hdrfilm", width=w, height=h, pixel_format="rgb", rfilter=dict(type="box")),
        ),
    )
    plane = dict(
        type="rectangle",
        to_world=T.look_at(origin=[0, 0.05, H], target=[0, 0, H], up=[0, 0, 1]),
        emitter=dict(type="area", radiance=dict(type="uniform", value=1.0)),
    )
    Y = np.array([0.2126729, 0.7151522, 0.072175])
    images = {}

    def make(emit=True):
        return flame([0, 0, 0], emit, tilt=tilt)

    marginal = make()
    marginal["emitter"]["nested_emitter"]["radiance"] = 1.0
    for name, props in [
        ("source", dict(light=make())),
        ("scalar", dict(light=marginal)),
        ("white", dict(back=plane)),
        ("filter", dict(volume=make(False), back=plane)),
        ("combined", dict(light=make(), back=plane)),
    ]:
        s = mi.load_dict(dict(**base, **props))
        office_light.prepare_scene(s)
        im = np.array(mi.render(s, seed=128, spp=256))
        assert np.isfinite(im).all()
        images[name] = im
        np.save(folder / f"path-{model}-{tilt}-{name}.npy", im)
        print(name, im.mean((0, 1)), (im @ Y).max())
    normalization = np.mean(images["white"] @ Y)
    intensity = (
        (images["source"] @ Y).sum() * (0.032 / h) ** 2 * 683 * ref["CIE"][:, 1].sum() / normalization
    )
    print("image cd", intensity, "white Y", normalization)
    scalar_ratio = (images["scalar"] @ Y).sum() / (images["source"] @ Y).sum()
    print("scalar cd", intensity * scalar_ratio, "change %", 100 * (scalar_ratio - 1))
    assert abs(scalar_ratio - 1) > 0.02
    residual = (images["source"] + images["filter"] - images["combined"]) @ Y
    print("superposition max/rms", abs(residual).max(), (residual**2).mean() ** 0.5)
    print(
        "center Y transmission",
        np.mean((images["filter"] @ Y)[h // 2 - 3 : h // 2 + 3, w // 2 - 3 : w // 2 + 3])
        / normalization,
    )
    print(
        "wick",
        np.mean((images["filter"] @ Y)[int(h * 0.88) : int(h * 0.89), w // 2 - 3 : w // 2 + 3])
        / normalization,
    )
    assert (
        np.max(np.abs(images["filter"][int(h * 0.88) : int(h * 0.89), w // 2 - 3 : w // 2 + 3])) < 1e-6
    )
    assert abs(residual).max() < 5e-6
    measured = (images["filter"] @ Y)[
        h // 2 - 3 : h // 2 + 3, w // 2 - 3 : w // 2 + 3
    ].mean() / normalization
    zero = np.zeros(1)
    reference = ref["trace"](zero, zero, zero, 256, model=model)[0, 3]
    predicted = np.average(reference ** (550.0 / ref["W"]), weights=ref["CIE"][:, 1])
    print("transmission predicted", predicted, "image difference", measured - predicted)
    assert abs(measured - predicted) < 0.003
    if target is None:
        target = ref["intensity"](0, 128, 96, model)[1]
    assert abs(intensity / target - 1) < 0.01
    return intensity


def setup_spectra():
    si = mi.SurfaceInteraction3f()
    si.wi = mi.Vector3f(0.0, 0.0, 1.0)
    si.wavelengths = mi.Spectrum(410.0, 480.0, 560.0, 700.0)
    for typ, value in [("scalar", 1.0), ("uniform", dict(type="uniform", value=1.0))]:
        obj = mi.load_dict(dict(type="area", radiance=value))
        data = np.asarray(obj.eval(si)).ravel()
        print("unit", typ, data)
        if typ == "uniform":
            assert np.all(data == 1)


def receiver(distance=0.5):
    """Check NEE by independently recovering axial cd from a small Lambertian patch."""
    T = mi.ScalarTransform4f
    D = distance
    # Floor normal +Y, camera at positive y, looking at (0, -D, H).
    center = [0, -D, H]
    patch = dict(
        type="rectangle",
        to_world=T.look_at(origin=center, target=[0, 0, H], up=[0, 0, 1]) @ T.scale(0.05),
        bsdf=dict(type="diffuse", reflectance=0.7),
    )
    sensor = dict(
        type="orthographic",
        near_clip=0.001,
        to_world=T.look_at(origin=[0, -D + 0.05, H], target=center, up=[0, 0, 1]) @ T.scale(0.001),
        film=dict(type="hdrfilm", width=64, height=64, rfilter=dict(type="box")),
    )
    values = []
    standard_errors = []
    for kind in ["path", "volpath"]:
        scene = mi.load_dict(
            dict(
                type="scene",
                integrator=dict(type=kind, max_depth=3),
                sensor=sensor,
                screen=patch,
                light=flame([0, 0, 0]),
            )
        )
        office_light.prepare_scene(scene)
        trials = []
        for seed in range(3):
            rgb = np.array(mi.render(scene, seed=512 + seed, spp=256)).mean((0, 1), dtype=float)
            L = (rgb @ [0.2126729, 0.7151522, 0.072175]) * 683 * ref["CIE"][:, 1].sum()
            trials.append(L * np.pi * D**2 / 0.7)
        print("patch", kind, "m", D, "cd", np.mean(trials), "SE", np.std(trials, ddof=1) / np.sqrt(3))
        values.append(np.mean(trials))
        standard_errors.append(np.std(trials, ddof=1) / np.sqrt(3))
    return np.array(values), standard_errors


def similarity():
    """Same optical centre, orthographic footprint scaled with the source."""
    T = mi.ScalarTransform4f
    Y = np.array([0.2126729, 0.7151522, 0.072175])
    out = []
    for yaw, elevation in [(0, 0), (79, -32), (180, 67)]:
        transform = T.translate([0, 0, H]) @ T.rotate([0, 0, 1], yaw) @ T.rotate([1, 0, 0], -elevation)
        values = []
        for scale in [1.0, 1 / 16]:
            sensor = dict(
                type="orthographic",
                near_clip=0.001,
                to_world=transform
                @ T.look_at(origin=[0, -0.1, 0], target=[0, 0, 0], up=[0, 0, 1])
                @ T.scale(scale * 0.0162),
                film=dict(type="hdrfilm", width=224, height=224, rfilter=dict(type="box")),
            )
            s = mi.load_dict(
                dict(
                    type="scene",
                    integrator=dict(type="volpath", max_depth=5),
                    sensor=sensor,
                    light=flame([0, 0, 0], size=scale),
                )
            )
            office_light.prepare_scene(s)
            L = np.array(mi.render(s, seed=128, spp=128))
            values.append(L * scale**2)
        A, B = values
        e = abs((A - B) @ Y)
        print(
            "size 1/16",
            yaw,
            elevation,
            "Y ratio",
            (B @ Y).sum() / (A @ Y).sum(),
            "relative L1",
            e.sum() / (A @ Y).sum(),
        )
        assert e.sum() / (A @ Y).sum() < 0.001
        assert np.max(abs((A - B).sum((0, 1), dtype=float))) / np.sum(A @ Y) < 0.0005
        out.append(
            dict(
                yaw=yaw,
                elevation=elevation,
                Y_ratio=(B @ Y).sum() / (A @ Y).sum(),
                L1=e.sum() / (A @ Y).sum(),
            )
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="cuda_ad_spectral")
    parser.add_argument("--model", choices=["soot", "zoned", "narrow"], default="soot")
    parser.add_argument("--bent", action="store_true")
    parser.add_argument("--size-control", action="store_true")
    parser.add_argument(
        "--unsplit", action="store_true", help="Also test the original single interpolant."
    )
    args = parser.parse_args()
    mi.set_variant(args.variant)
    if args.unsplit:
        assert args.model == "soot"
        print("single table")
        run(LightField(generate(branch="auto"), split=False))
    print("two tables plus analytic branch")
    target = None
    if args.bent:
        assert args.model != "soot" and not args.unsplit
    f = register(model=args.model, bent=args.bent)
    saved = {}
    if args.bent:
        from bent128 import wick

        saved["curved"] = bent_run(f)
        target = wick["power"](ref, side=128, model=args.model)
    else:
        run(f)
    setup_spectra()
    axis = camera(model=args.model, target=target)
    rotated = camera(model=args.model, tilt=-4.0, target=target)
    print("rotated/axis", rotated / axis)
    assert abs(rotated / axis - 1) < 1e-4
    patch, standard_errors = receiver()
    print("ratio", patch / axis)
    assert np.max(abs(patch / axis - 1)) < 0.02
    saved.update(
        variant=args.variant,
        model=args.model,
        bent=args.bent,
        camera_cd=axis,
        tilted_cd=rotated,
        patch_cd=patch.tolist(),
        patch_se=standard_errors,
    )
    if args.size_control:
        saved["size"] = similarity()
    key = args.model + ("-bent" if args.bent else "") + "-" + args.variant
    (folder / f"test-{key}.json").write_text(json.dumps(saved, indent=2, allow_nan=False))
