"""Spectral debug film with overlapping response bands and direct CIE channels."""

from pathlib import Path
import json
import numpy as np
import drjit as dr

ROOT = Path(__file__).resolve().parent
W = np.arange(380.0, 781.0)


def spec(values):
    return {
        "type": "regular",
        "wavelength_min": 380.0,
        "wavelength_max": 780.0,
        "values": ", ".join(f"{x:.9g}" for x in values),
    }


def configure(scene):
    old = scene["sensor"]["film"]
    film = {
        "type": "specfilm",
        "width": old["width"],
        "height": old["height"],
        "component_format": "float32",
        "rfilter": old["rfilter"],
    }
    metadata = {}
    for center in range(380, 781, 20):
        response = np.maximum(1 - np.abs(W - center) / 20, 0)
        name = f"band{center:03d}"
        film[name] = spec(response)
        metadata[name] = {
            "center_nm": center,
            "response": "triangle",
            "area_nm": float(np.trapezoid(response, W)),
        }
    for center in range(584, 597):
        response = np.maximum(1 - np.abs(W - center), 0)
        name = f"fine{center:03d}"
        film[name] = spec(response)
        metadata[name] = {
            "center_nm": center,
            "response": "triangle",
            "area_nm": float(np.trapezoid(response, W)),
        }
    cmf = np.loadtxt(
        ROOT.parent / "experiments/neon/74-neon/CIE_xyz_1931_2deg.csv", delimiter=","
    )
    for k, col in zip("XYZ", (1, 2, 3)):
        name = "xyz" + k
        response = np.interp(W, cmf[:, 0], cmf[:, col])
        film[name] = spec(response)
        metadata[name] = {
            "response": "CIE 1931 2deg",
            "area_nm": float(np.trapezoid(response, W)),
        }
    film["total"] = spec(np.ones_like(W))
    metadata["total"] = {"response": "flat 380-780 nm", "area_nm": 400.0}
    # This extra positive SRF only improves proposal density; other channels
    # remain separately weighted by specfilm. It is not a camera filter.
    import sodium108

    data = sodium108.load_spectrum()
    source = np.interp(W, data[:, 0], data[:, 1])
    film["focus"] = spec(12 * source / source.max())
    metadata["focus"] = {
        "response": "12x LICA measured relative SPD",
        "area_nm": float(np.trapezoid(12 * source / source.max(), W)),
    }
    scene["sensor"]["film"] = film
    return metadata


def render(mi, scene, a, i):
    count = a.spp // a.batch
    if a.batch <= 0 or a.spp % a.batch:
        raise ValueError("spectral film needs positive batch dividing spp")
    film = scene.sensors()[0].film()
    total = None
    for j in range(count):
        scene.integrator().render(
            scene, spp=a.batch, seed=a.seed + i * count + j, develop=False
        )
        block = film.storage()
        assert block.shape[-1] == len(film.base_channels()) + 1
        total = dr.copy(block) if total is None else total + block
        dr.eval(total)
    return np.asarray(total[:, :, :-1] / total[:, :, -1:])


def metadata(scene, values, out):
    channels = scene.sensors()[0].film().base_channels()
    assert set(channels) == set(values)
    (out / "spectral-bands.json").write_bytes(
        (
            json.dumps(
                {
                    "channels": channels,
                    "bands": values,
                    "wavelength_nm": [380, 780, 1],
                    "note": "channels are band integrals, not raw 1nm samples; file stores linear weighted radiance",
                },
                indent=2,
            )
            + "\n"
        ).encode()
    )
