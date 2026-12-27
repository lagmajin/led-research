"""Two hypothetical emission lines, one linear photosite, full well = 1."""
import numpy as np


def check():
    rng = np.random.default_rng(129)
    # Per-line response for a green-filter photosite to 436 and 546 nm.
    signal = np.array([[.02, .08], [.8, 7.2]])
    weights = np.array([.5, .5])
    samples = signal / weights
    print("coverage  reference  spatial_clip  wavelength_clip  joint_clip")
    for p in (0., 1/64, .0625, .125, .5, 1.):
        w = np.array([1-p, p])
        means = samples @ weights
        reference = min(w @ means, 1.)
        spatial = w @ np.minimum(means, 1.)
        spectral = np.minimum(w @ samples, 1.) @ weights
        joint = w @ np.minimum(samples, 1.) @ weights
        print(f"{p:.6f} {reference:.6f} {spatial:.6f} {spectral:.6f} {joint:.6f}")
        assert joint <= min(spatial, spectral) + 1e-14
        assert max(spatial, spectral) <= reference + 1e-14
        if p == .0625:
            np.testing.assert_allclose([reference, spatial, spectral, joint],
                                       [.59375, .15625, .56875, .15625])
    # Random nonnegative sample arrays test the general identity.
    for _ in range(256):
        x = rng.uniform(0., 5., 128)
        rng.shuffle(x)
        loss = min(x.mean(), 1.) - np.minimum(x, 1.).mean()
        exact = min(np.maximum(0., x-1.).mean(), np.maximum(0., 1.-x).mean())
        assert abs(loss - exact) < 1e-14


if __name__ == "__main__":
    check()
