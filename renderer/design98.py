"""Optional lighting design study, relative radiance, coordinates in metres."""

from pathlib import Path
import numpy as np

w = np.arange(380.0, 781.0)
cmf = np.loadtxt(
    Path(__file__).resolve().parents[1]
    / "experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv",
    delimiter=",",
)
xyz = np.array([np.interp(w, cmf[:, 0], c) for c in cmf[:, 1:].T])


def planck(k):
    v = w**-5 / np.expm1(1.438776877e7 / (w * k))
    return v * (xyz[1].sum() / (xyz[1] @ v))


def spd(k, power):
    return dict(
        type="regular",
        wavelength_min=380.0,
        wavelength_max=780.0,
        values=", ".join(map(str, planck(k) * power)),
    )


def adapt(x, k=3800):
    # Bradford white adaptation of linear sRGB
    M = np.array(
        [
            [0.8951, 0.2664, -0.1614],
            [-0.7502, 1.7135, 0.0367],
            [0.0389, -0.0685, 1.0296],
        ]
    )
    R = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.072175],
            [0.0193339, 0.119192, 0.9503041],
        ]
    )
    white = xyz @ planck(k)
    A = M @ R
    return x @ (
        np.linalg.inv(A) @ np.diag((A @ np.ones(3)) / (M @ (white / white[1]))) @ A
    ).T.astype("f")


def fixtures(scene, T, box, wide=False):
    def area(name, pose, k, power, weight, shape="rectangle"):
        scene[name] = dict(
            type=shape,
            to_world=pose,
            emitter=dict(type="area", radiance=spd(k, power), sampling_weight=weight),
        )

    for i in range(6):
        x, y, z = scene[f"bulb{i}"]["center"]
        scene[f"bulb{i}"]["emitter"]["radiance"] = spd(2700, 0.033)
        # Recessed round diffuser with trim and central suspension.
        area(
            f"pool{i}",
            T.translate([x, y, 2.677]) @ T.rotate([1, 0, 0], 180) @ T.scale(0.138),
            4000,
            0.006,
            0.6,
            "disk",
        )
        scene[f"trim{i}"] = dict(
            type="cylinder",
            p0=[x, y, 2.664],
            p1=[x, y, 2.708],
            radius=0.143,
            bsdf=dict(type="roughconductor", material="Al", alpha=0.28),
        )
        scene[f"foot{i}"] = dict(
            type="cylinder",
            p0=[x, y, 2.633],
            p1=[x, y, 2.676],
            radius=0.032,
            bsdf=dict(type="roughconductor", material="Al", alpha=0.23),
        )
        scene[f"button{i}"] = dict(
            type="disk",
            to_world=T.translate([x, y, 2.633]) @ T.scale(0.032),
            bsdf=dict(type="roughconductor", material="Al", alpha=0.23),
        )
    for i in range(3):
        z = 1.29 + 0.51 * i
        # Recess the strip behind a lip. Break each shelf into two circuits.
        scene.pop(f"strip{i}")
        for j, x in enumerate([-2.59, -0.21]):
            area(
                f"strip{i}_{j}",
                T.translate([x, 4.525, z])
                @ T.rotate([1, 0, 0], -156)
                @ T.scale([1.148, 0.024, 1]),
                3500,
                0.017,
                1.8,
            )
        box(f"lip{i}", [-1.4, 4.476, z + 0.005], [2.39, 0.013, 0.027], 0.07, 0.12)
    for i, x in enumerate([-3.78, -2.17, -0.53, 0.97]):
        box(
            f"upright{i}",
            [x, 4.457, 1.56],
            [0.056 if wide else 0.016, 0.019, 0.785],
            0.07,
            0.12,
        )
        for j, z in enumerate([1.06, 1.57, 2.08]):
            area(
                f"stripPost{i}_{j}",
                T.translate([x, 4.479, z])
                @ T.rotate([1, 0, 0], -90)
                @ T.scale([0.05 if wide else 0.010, 0.196, 1]),
                3500,
                0.005 if wide else 0.025,
                0.175,
            )
    for i, y in enumerate([0.95, 2.38, 3.81]):
        pos = [-3.66, y, 2.64]
        scene[f"poolWash{i}"] = dict(
            type="spot",
            to_world=T.look_at(origin=pos, target=[-4.02, y, 1.38], up=[0, 1, 0]),
            intensity=spd(3500, 0.0036),
            cutoff_angle=28.0,
            beam_width=11.0,
            sampling_weight=1.4,
        )
        scene[f"can{i}"] = dict(
            type="cylinder",
            p0=[-3.66, y, 2.65],
            p1=[-3.66, y, 2.71],
            radius=0.049,
            bsdf=dict(type="roughconductor", material="Al", alpha=0.32),
        )
    # Cool off-camera luminous opening. Night sky remains unchanged.
    area(
        "bayWindow",
        T.translate([-0.65, -0.42, 1.45])
        @ T.rotate([1, 0, 0], -90)
        @ T.scale([2.75, 1.05, 1]),
        6100,
        0.00029,
        2.2,
    )
    scene["bartop"]["bsdf"].update(alpha=0.075, int_ior=1.52)
    finish_labels(scene)


def finish_labels(scene):
    # The glTF labels use a paper-like rough finish.
    for key, obj in scene.items():
        if (
            key.startswith("asset1_")
            and obj.get("type") == "shapegroup"
            and int(key.split("_")[1]) % 4 == 3
        ):
            mat = obj["shape"]["bsdf"]
            while "bsdf" in mat:
                mat = mat["bsdf"]
            if mat["type"] == "roughplastic":
                mat.update(alpha=0.36, int_ior=1.46)
