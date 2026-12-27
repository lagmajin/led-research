"""Unbiased mixture importance proposal for a perspective sensor's spectral sample.

The mixture preserves the original sensor response. All wavelengths retain at
least 25% of the baseline latent-density support. The four intervals are 0.25
apart because Mitsuba shifts the shared spectral sample by quarter periods.
"""

from copy import deepcopy

BASE_MIX = 0.25
# RGB wavelength warp maps this interval to approximately 587--593 nm.
BAND_START = 0.154317743
BAND_WIDTH = 0.020610104


def register(mi):
    import drjit as dr

    class SodiumSensor(mi.Sensor):
        def __init__(self, props):
            mi.Sensor.__init__(self, props)
            self.nested = props["nested"]

        @staticmethod
        def proposal(sample):
            t = (sample - BASE_MIX) / (1.0 - BASE_MIX)
            bands = t * 4.0
            index = dr.minimum(dr.floor(bands), 3.0)
            guided = BAND_START + 0.25 * index + BAND_WIDTH * (bands - index)
            u = dr.select(sample < BASE_MIX, sample / BASE_MIX, guided)
            phase = u - dr.floor(4.0 * u) * 0.25
            inside = (phase >= BAND_START) & (phase < BAND_START + BAND_WIDTH)
            density = BASE_MIX + dr.select(
                inside, (1.0 - BASE_MIX) / (4.0 * BAND_WIDTH), 0.0
            )
            return u, density

        def sample_ray(self, time, sample1, sample2, sample3, active=True):
            u, density = self.proposal(sample1)
            ray, weight = self.nested.sample_ray(time, u, sample2, sample3, active)
            return ray, weight / density

        def sample_ray_differential(self, time, sample1, sample2, sample3, active=True):
            u, density = self.proposal(sample1)
            ray, weight = self.nested.sample_ray_differential(
                time, u, sample2, sample3, active
            )
            return ray, weight / density

        def bbox(self):
            return self.nested.bbox()

        def to_string(self):
            return "SodiumSensor109[nonzero mixture spectral sampling]"

    mi.register_sensor("sodium109_sensor", lambda props: SodiumSensor(props))


def wrap_sensor(scene):
    """Wrap a perspective camera in-place while retaining its exact film and sampler."""
    inner = scene["sensor"]
    if inner.get("type") != "perspective":
        raise ValueError("sodium109 supports perspective sensors only")
    scene["sensor"] = {
        "type": "sodium109_sensor",
        "nested": inner,
        "film": deepcopy(inner["film"]),
        "sampler": deepcopy(inner["sampler"]),
    }


def puddle_mask(scene, path, width, height):
    import drjit as dr
    import mitsuba as mi
    import numpy as np

    idx = dr.arange(mi.UInt32, width * height)
    sensor = scene.sensors()[0]
    ray, _ = sensor.sample_ray(
        0,
        0.5,
        mi.Point2f((idx % width + 0.5) / width, (idx // width + 0.5) / height),
        mi.Point2f(0.5),
    )
    si = scene.ray_intersect(ray)
    candidates = [shape for shape in scene.shapes() if shape.id() == "water"]
    if len(candidates) != 1:
        raise ValueError(f"expected one water surface, got {len(candidates)}")
    mask = np.array(si.shape == mi.ShapePtr(candidates[0])).reshape(height, width)
    if not mask.any():
        raise ValueError("water is not visible from this camera")
    np.save(path / "puddle-mask.npy", mask)
    print("water primary-ray pixels", int(mask.sum()), flush=True)
