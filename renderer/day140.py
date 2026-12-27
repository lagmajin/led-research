"""Eindhoven DL_NL geometry and measured spectral inputs. Run from repository root."""

from pathlib import Path
import sys, time
import numpy as np
from office_realistic import mi, rh
from lightlab import ROOT

mi.set_variant("cuda_ad_spectral")
mi.set_log_level(mi.LogLevel.Error)
T = mi.ScalarTransform4f
root = ROOT / "renderer/local-data/zen92/Data"
out = ROOT / "renderer/output140"
out.mkdir(exist_ok=True)
lab = ROOT / "experiments/radiometry/140-daylight"


def find(name):
    return next(root.rglob("DL_NL_" + name))


materials = dict(
    zip(
        [
            "Window shadings",
            "Indoor walls",
            "Window frame",
            "Ceiling",
            "Floor",
            "Main walls",
            "Table",
            "Table feet",
            "Computer screen",
            "Computer grey parts",
            "Computer black parts",
            "Parapet wall",
            "Balcony handrail",
            "Balcony floor",
            "Building",
            "Ground",
            "Trees",
            "Glazing",
        ],
        [
            "WhiteWindowShading",
            "WhitePlasticPartition",
            "WhiteWindowFrame",
            "WhiteCeiling",
            "GreyCarpet",
            "WhitePlasterWall",
            "GreyTableTop",
            "BlackTableFoot",
            "BlackScreenWindow",
            "GreyScreenFrame",
            "BlackScreenFrame",
            "WhiteWoodParapet",
            "GreyBalconyHandrail",
            "GreyBalconyFloor",
            "NeighboringBuilding",
            "Ground",
            "Trees",
            "Glass",
        ],
        strict=True,
    )
)


def meshes():
    doc = rh.File3dm.Read(str(find("*Lark.3dm")))
    groups = {k: ([], []) for k in materials.values()}
    for ob in doc.Objects:
        layer = doc.Layers[ob.Attributes.LayerIndex].Name
        if layer not in materials:
            continue
        vs, fs = groups[materials[layer]]
        g = ob.Geometry
        parts = [face.GetMesh(rh.MeshType.Render) for face in g.Faces] if isinstance(g, rh.Brep) else [g]
        for m in parts:
            if not hasattr(m, "Vertices"):
                continue
            b = len(vs)
            vs.extend([(p.X, p.Y, p.Z) for p in m.Vertices])
            for a, c, d, e in m.Faces:
                fs.append((a + b, c + b, d + b))
                if d != e:
                    fs.append((a + b, d + b, e + b))
    for key, (v, f) in groups.items():
        print(key, len(f), flush=True)
        if not f:
            continue
        with (out / (key + ".ply")).open("w") as file:
            file.write(
                f"ply\nformat ascii 1.0\nelement vertex {len(v)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(f)}\nproperty list uchar int vertex_indices\nend_header\n"
            )
            np.savetxt(file, v, fmt="%.7f")
            np.savetxt(file, np.c_[np.full(len(f), 3), f], fmt="%d")


nm = np.arange(380, 781)


def sp(v):
    return dict(type="regular", wavelength_min=380.0, wavelength_max=780.0, values=",".join(map(str, v)))


def geometry():
    result = {}
    for key in materials.values():
        path = str(out / (key + ".ply"))
        if not Path(path).exists():
            continue
        if key == "Glass":
            table = np.loadtxt(find("*Glazing.usr"), skiprows=22)
            trans = np.interp(nm, 1000 * table[:, 0], table[:, 1])
            # Effective double glazing: two thin dielectric panes, normal absorption calibrated to assembly.
            r = ((1.52 - 1) / (1.52 + 1)) ** 2
            scale = np.sqrt(trans) / ((1 - r) / (1 + r))
            assert scale.max() < 1
            for i in range(2):
                result["pane" + str(i)] = dict(
                    type="ply",
                    filename=path,
                    to_world=T.translate([0.021 * i, 0, 0]),
                    bsdf=dict(
                        type="thindielectric",
                        int_ior=1.52,
                        ext_ior=1.0,
                        specular_transmittance=sp(scale),
                    ),
                )
            continue
        if key == "Trees":
            # DL_NL Trees: neutral straight-through transmission, no diffuse component.
            result[key] = dict(
                type="ply",
                filename=path,
                bsdf=dict(type="mask", opacity=0.33, nested=dict(type="diffuse", reflectance=0.0)),
            )
            continue
        else:
            a = np.loadtxt(find("*_" + key + "_Lark.txt"))
            v = np.interp(nm, a[:, 0], a[:, 1])
        result[key] = dict(
            type="ply",
            filename=path,
            bsdf=dict(type="twosided", material=dict(type="diffuse", reflectance=sp(v))),
        )
    return result


if __name__ == "__main__" and "mesh" in sys.argv:
    meshes()
    print(geometry().keys())
    sys.exit()

from sky140 import solar, atmosphere
import office_directional_window as ow
import drjit as dr

ow.register(mi, lambda w: (3 / 7) * (1 + 2 * dr.abs(w.z)))
eyes = [[1.203, -4.307, 11.3], [2.303, -3.457, 11.3], [4.714, -4.307, 11.3]]
normals = [[-1, 0, 0], [0, -1, 0], [1, 0, 0]]


def loadcsv(f):
    return np.genfromtxt(f, delimiter=",", skip_header=1)


def weather(hour, clear=False):
    sun = solar(hour)
    beam, _ = atmosphere(nm, sun[2], 0)
    if clear:
        fraction = 0.0 if clear is True else float(clear)
        b, d = atmosphere(nm, sun[2], fraction)
        return (
            d / np.trapezoid(d, nm) * sun[2] * (50 + fraction * 100),
            b / np.trapezoid(beam, nm) * 320,
            sun,
        )
    raw = loadcsv(find("Sky_200305.csv"))
    spec = raw[np.argmin(abs(raw[:, 2] - hour)), 3:]
    solar_data = loadcsv(next((root / "Measurements/SkyIrradiance/Processed_csv").glob("DL_NL*csv")))
    row = solar_data[
        (solar_data[:, 0] == 3) & (solar_data[:, 1] == 5) & np.isclose(solar_data[:, 2], hour)
    ][0]
    direct = beam
    return (
        spec / np.trapezoid(spec, nm) * 0.46 * row[4],
        direct / np.trapezoid(direct, nm) * 0.42 * max(0.0, row[5]),
        sun,
    )


def scene(hour, clear=False, depth=18, meters=False, small=False, *, modify=None):
    diffuse, beam, sun = weather(hour, clear)
    obj = dict(type="scene", integrator=dict(type="path", max_depth=depth, rr_depth=6), **geometry())
    plugin = "office_directional_window"
    if clear:
        fraction = 0.0 if clear is True else float(clear)
        plugin = "sky140_" + str(int(hour * 100)) + "_" + str(int(fraction * 100))

        def phase(w):
            mu = dr.dot(w, mi.Vector3f(*sun.tolist()))
            return (1 - fraction) * (1 + mu * mu) / (1.25 + 0.25 * float(sun[2]) ** 2) + fraction * (
                3 / 7
            ) * (1 + 2 * dr.abs(w.z))

        ow.register(mi, phase, plugin)
    obj["sky"] = dict(type=plugin, nested_emitter=dict(type="constant", radiance=sp(diffuse / np.pi)))
    if beam.max() > 0:
        obj["sun"] = dict(type="directional", direction=(-sun).tolist(), irradiance=sp(beam))

    def film(w, h):
        return dict(type="hdrfilm", width=w, height=h, pixel_format="xyz", rfilter=dict(type="box"))

    if meters:
        for i, (p, n) in enumerate(zip(eyes, normals)):
            obj["meter" + str(i)] = dict(
                type="disk",
                to_world=T.look_at(origin=p, target=(np.array(p) + n).tolist(), up=[0, 0, 1])
                @ T.scale(0.004),
                sensor=dict(type="irradiancemeter", film=film(1, 1)),
            )
    else:
        obj["camera"] = dict(
            type="perspective",
            to_world=T.look_at(origin=[4.38, -3.14, 11.62], target=[1.25, -4.4, 11.28], up=[0, 0, 1]),
            fov=76.0,
            film=film(480, 270) if small else film(1920, 1080),
        )
    if modify is not None:
        modify(obj)
    sc = mi.load_dict(obj, optimize=False)
    ow.prepare_scene(sc)
    return sc


def photo(hour, clear=False, small=False, spp=64):
    name = (
        ("sun" if clear is True else "mixed" if clear else "sky")
        + str(hour)
        + ("_small" if small else "")
    )
    start = time.perf_counter()
    sc = scene(hour, clear, small=small)
    total = 0
    for k in range(spp // 16):
        im = np.array(mi.render(sc, seed=14000 + k, spp=16))
        assert np.isfinite(im).all()
        total = total + im
    a = total / (spp // 16)
    print(
        name, a.shape, np.percentile(a[:, :, 1], [20, 50, 95]), time.perf_counter() - start, flush=True
    )
    np.save(out / (name + ".npy"), a)
    denoiser = mi.OptixDenoiser(input_size=(a.shape[1], a.shape[0]))
    filtered = np.array(denoiser(mi.TensorXf(a)))
    develop(filtered, name)


def develop(a, name):
    from PIL import Image

    rgb = a @ np.array([[3.2406, -0.9689, 0.0557], [-1.5372, 1.8758, -0.204], [-0.4986, 0.0415, 1.057]])
    rgb = np.maximum(rgb * 220, 0)
    rgb = rgb / (1 + rgb)
    Image.fromarray(
        np.uint8(255 * np.where(rgb < 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055))
    ).save(out / (name + ".png"))


def meters(hour, depth=18, spp=131072):
    sc = scene(hour, depth=depth, meters=True)
    values = []
    for sensor in sc.sensors():
        v = np.array(mi.render(sc, sensor=sensor, seed=140, spp=spp))[0, 0]
        values.append(v)
    return np.array(values)


if __name__ == "__main__":
    if "fhd" in sys.argv:
        for hour in [12, 8, 17, 10, 15, 16]:
            photo(hour, spp=768)
        photo(16, clear=True, spp=768)
        photo(16, clear=0.5, spp=768)
    if "preview" in sys.argv:
        photo(12, small=True)
        print(meters(12))
