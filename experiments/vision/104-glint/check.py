"""Equal glint pair through an idealized angular Gaussian PSF."""
import numpy as np

sigma = np.deg2rad(1 / 60)
d, w = 0.80, 0.18  # mm
critical = np.sqrt((d / 2)**2 - w**2) / (1000 * sigma)
print(f"critical_m {critical:.6f}")
t = np.linspace(0, 12, 120001)


def profile(x, q):
    return (np.exp(-0.5 * (x-q)**2) + np.exp(-0.5 * (x+q)**2)) / 2


print("D_m q peaks dip_pct max_error_pct rms_pct")
for distance in (0.3, 0.5, 1, 1.25, 1.5, 2, 4):
    q = d / (2 * np.hypot(w, 1000 * distance * sigma))
    pair = profile(t, q)
    a = np.hypot(1, q)
    merged = np.exp(-0.5 * (t/a)**2) / a
    peaks = 1 + int(pair.argmax() > 0)
    assert peaks == (2 if distance < critical else 1)
    assert np.all(np.diff(pair[:pair.argmax()+1]) > 0)
    assert np.all(np.diff(pair[pair.argmax():]) < 0)
    dip = 100 * (1 - pair[0]/pair.max())
    error = 100 * (merged - pair) / pair.max()
    maximum = np.abs(error).max()
    rms = np.sqrt(np.mean(error**2))
    print(f"{distance:.2f} {q:.5f} {peaks} {dip:.4f} {maximum:.4f} {rms:.4f}")
    if distance == 1.25:
        assert peaks == 1 and maximum > 10
    if distance == 4:
        assert maximum < 1

rng = np.random.default_rng(104)
x = rng.uniform(-4, 4, 10000)
q = rng.uniform(0, d / (2*w), x.size)
h = 1e-5
numeric = (np.log(profile(x+h, q)) - np.log(profile(x-h, q))) / (2*h)
err = np.max(np.abs(numeric - (q*np.tanh(q*x) - x)))
print(f"log_derivative_max_error {err:.3e}")
assert err < 1e-8
