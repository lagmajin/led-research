"""GR100-inspired 90 W SOX luminaire with an approximate directional profile."""

from pathlib import Path
import hashlib, io, urllib.request
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "local-data/sodium108/lps.txt"
URL = "https://guaix.fis.ucm.es/sites/default/files/lamps_spectra/LPS_Low_Pressure_Sodium_1701K_LICA_cor.txt"
SHA = "f28efc1d1777d9b99866fb1c2a2ef56938d85b6ac204e35642ab067c40c26380"
# Approximate reading of a single polar curve, cd/klm.
ANGLES = np.array([0, 20, 30, 40, 50, 60, 65, 70, 75, 79, 85, 90.0])
VALUES = np.array([125, 128, 125, 105, 100, 135, 180, 220, 190, 130, 80, 40.0])
LUMENS = 12250.0 * 0.70
AREA = 0.58 * 0.12


def load_spectrum():
    if not DATA.exists():
        DATA.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=40) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != SHA:
            raise ValueError("LPS data changed; review source before using")
        DATA.write_bytes(content)
    content = DATA.read_bytes()
    if hashlib.sha256(content).hexdigest() != SHA:
        raise ValueError("LPS data changed; review source before using")
    lines = content.decode("latin-1").splitlines()
    start = lines.index("W\tS") + 1
    a = np.loadtxt(io.StringIO("\n".join(lines[start:])), comments="#")
    assert a.shape == (601, 2) and np.all(a[:, 1] >= 0)
    return a


def angular_integral():
    mu = np.linspace(0, 1, 100001)
    theta = np.degrees(np.arccos(mu))
    curve = np.interp(theta, ANGLES, VALUES)
    factor = np.minimum(1, mu / 0.1)
    return 2 * np.pi * np.trapezoid(curve * factor, mu)


def register(mi):
    import drjit as dr

    tab = mi.Float(np.interp(np.arange(91), ANGLES, VALUES).astype("f"))

    class Directional(mi.Emitter):
        def __init__(self, props):
            mi.Emitter.__init__(self, props)
            self.nested = props["nested_emitter"]
            self.m_flags = self.nested.flags()

        def prepare(self):
            self.nested.set_shape(self.get_shape())

        def factor(self, w):
            mu = dr.maximum(-w.z, 0.0)
            angle = dr.clip(dr.acos(dr.clip(mu, 0, 1)) * (180 / np.pi), 0.0, 90.0)
            j = dr.minimum(mi.UInt32(angle), 89)
            v = dr.lerp(
                dr.gather(mi.Float, tab, j),
                dr.gather(mi.Float, tab, j + 1),
                angle - mi.Float(j),
            )
            return dr.select(mu > 0, v / dr.maximum(mu, 0.1), 0.0)

        def eval(self, si, active):
            return self.nested.eval(si, active) * self.factor(si.to_world(si.wi))

        def sample_direction(self, it, sample, active):
            ds, w = self.nested.sample_direction(it, sample, active)
            return ds, w * self.factor(-ds.d)

        def eval_direction(self, it, ds, active):
            return self.nested.eval_direction(it, ds, active) * self.factor(-ds.d)

        def pdf_direction(self, it, ds, active):
            return self.nested.pdf_direction(it, ds, active)

        def sample_ray(self, time, s1, s2, s3, active):
            ray, w = self.nested.sample_ray(time, s1, s2, s3, active)
            return ray, w * self.factor(ray.d)

        def bbox(self):
            return self.nested.bbox()

        def to_string(self):
            return "GR100 approximate measured polar profile"

    mi.register_emitter("sodium108_directional", lambda props: Directional(props))


def apply(scene, mi, T, mode):
    cmf = np.loadtxt(
        ROOT.parent / "experiments/neon/74-neon/CIE_xyz_1931_2deg.csv", delimiter=","
    )
    measured = load_spectrum()
    source = (
        measured
        if mode == "sodium"
        else np.loadtxt(ROOT / "local-data/acuvivid.csv", delimiter=",")
    )
    w = np.arange(380.0, 781.0)
    sp = np.interp(w, source[:, 0], source[:, 1], left=0, right=0)
    y = np.interp(w, cmf[:, 0], cmf[:, 2])
    val = 683 * np.trapezoid(sp * y, w)
    scale = LUMENS / (AREA * angular_integral() * val)
    rad = {
        "type": "regular",
        "wavelength_min": 380.0,
        "wavelength_max": 780.0,
        "values": ", ".join(map(str, sp * scale)),
    }
    scene["nightfill"]["scale"] = 0.000006
    scene.pop("neon", None)
    scene.pop("sign", None)
    for key in list(scene):
        if key.endswith("lit") and key.startswith("bay"):
            scene.pop(key)
    scene["sensor"]["to_world"] = T.look_at(
        origin=[4.3, -10.3, 2.4], target=[0.3, -0.5, 2.7], up=[0, 0, 1]
    )
    scene["sensor"]["fov"] = 76.0
    for j, (xx, color) in enumerate(
        [
            (-1.8, [0.75, 0.07, 0.04]),
            (-1.1, [0.04, 0.16, 0.75]),
            (-0.4, [0.9, 0.7, 0.02]),
        ]
    ):
        scene[f"panel108_{j}"] = {
            "type": "cube",
            "to_world": T.translate([xx, -0.36, 1.3]) @ T.scale([0.28, 0.025, 0.38]),
            "bsdf": {"type": "diffuse", "reflectance": {"type": "rgb", "value": color}},
        }
    metal = {"type": "roughconductor", "material": "Al", "alpha": 0.25}
    dark = {"type": "roughplastic", "alpha": 0.2, "diffuse_reflectance": 0.19}
    cover = {"type": "roughplastic", "alpha": 0.2, "diffuse_reflectance": 0.65}
    for n, x in enumerate([-4.0, 2.7]):
        py = -1.55
        scene[f"pole108_{n}"] = {
            "type": "cylinder",
            "p0": [x, py, 0],
            "p1": [x, py, 5.8],
            "radius": 0.065,
            "bsdf": metal,
        }
        scene[f"base108_{n}"] = {
            "type": "cylinder",
            "p0": [x, py, 0],
            "p1": [x, py, 0.35],
            "radius": 0.10,
            "bsdf": dark,
        }
        scene[f"arm108_{n}"] = {
            "type": "cylinder",
            "p0": [x, py, 5.8],
            "p1": [x, py - 0.75, 5.8],
            "radius": 0.027,
            "bsdf": metal,
        }
        xx = x
        yy = py - 0.87
        z = 5.8
        scene[f"canopy108_{n}"] = {
            "type": "cube",
            "to_world": T.translate([xx, yy, z]) @ T.scale([0.3335, 0.093, 0.032]),
            "bsdf": cover,
        }
        scene[f"bowlleft108_{n}"] = {
            "type": "cube",
            "to_world": T.translate([xx, yy - 0.085, z - 0.10])
            @ T.scale([0.32, 0.006, 0.052]),
            "bsdf": dark,
        }
        scene[f"bowlright108_{n}"] = {
            "type": "cube",
            "to_world": T.translate([xx, yy + 0.085, z - 0.10])
            @ T.scale([0.32, 0.006, 0.052]),
            "bsdf": dark,
        }
        scene[f"lensrim108_{n}"] = {
            "type": "cube",
            "to_world": T.translate([xx, yy, z - 0.155])
            @ T.scale([0.325, 0.090, 0.018]),
            "bsdf": dark,
        }
        face = {
            "type": "rectangle",
            "to_world": T.translate([xx, yy, z - 0.176])
            @ T.rotate([1, 0, 0], 180)
            @ T.scale([0.29, 0.06, 1]),
            "bsdf": {"type": "diffuse", "reflectance": 0.0},
        }
        face["emitter"] = {
            "type": "sodium108_directional",
            "nested_emitter": {"type": "area", "radiance": rad},
        }
        scene[f"face108_{n}"] = face
    print(
        "LPS",
        mode,
        "lamp lm",
        LUMENS,
        "angular integral",
        angular_integral(),
        "spectrum Y integral",
        val,
        flush=True,
    )


def prepare(scene):
    for emitter in scene.emitters():
        if hasattr(emitter, "prepare"):
            emitter.prepare()
