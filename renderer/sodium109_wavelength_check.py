import sys, tempfile, numpy as np

sys.path.insert(0, tempfile.gettempdir() + "/mitsuba-rgltest")
import mitsuba as mi

mi.set_variant("cuda_ad_spectral")
lo, hi = 0.154317743, 0.174927847
eps = 2e-6
for k in range(4):
    for label, u in [
        ("lower-out", lo + 0.25 * k - eps),
        ("lower-in", lo + 0.25 * k + eps),
        ("upper-in", hi + 0.25 * k - eps),
        ("upper-out", hi + 0.25 * k + eps),
    ]:
        wavelengths = np.array(
            mi.sample_rgb_spectrum(mi.sample_shifted(mi.Float(u)))[0]
        ).ravel()
        count = np.sum((wavelengths >= 587) & (wavelengths <= 593))
        print(k, label, f"{u:.9f}", count)
        assert count == (1 if label.endswith("-in") else 0)
print("all 16 spectral interval boundaries passed")
