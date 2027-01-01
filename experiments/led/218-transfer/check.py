"""Reuse experiment 217 white-preserving LED fits on two-reflection paths."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy
import sys
import numpy as np

here = Path(__file__).resolve().parent
# Never forward --prepare, which would overwrite 217.
prepare = "--prepare" in sys.argv
if prepare:
    sys.argv.remove("--prepare")
with redirect_stdout(StringIO()):
    old = runpy.run_path(str(here.parent / "217-residual/check.py"))
R, M, start, N, white, source, opt, target, lab, de00 = (
    old[key] for key in ("R", "M", "start", "N", "white", "source",
                        "opt", "target", "lab", "de00")
)
# Symmetric pairs with replacement, held-out materials only.
i, j = np.triu_indices(14)
P = R[~old["train"]]
H = P[i] * P[j]
assert H.shape == (105, 401)
assert np.array_equal(H, P[j] * P[i])
path = here / "pairs.csv"
if prepare:
    assert source is not None
    np.savetxt(path, 683 * (H * source) @ M, delimiter=",", fmt="%.16e")
ref = np.loadtxt(path, delimiter=",")
if source is not None:
    np.testing.assert_allclose(ref, 683 * (H * source) @ M, rtol=1e-12)
    print("UL input verified")
assert ref.shape == (105, 3)
B, V = [683 * (H * f) @ M for f in (start, N)]
for t in np.random.default_rng(218).uniform(0, old["limit"], 32):
    assert abs(B + t * V - 683 * (H * (start + t*N)) @ M).max() < 1e-9

print("one-bounce fitted t", target)
for factor in [1., .25]:
    print("F", factor, "method, n, mean, median, p95, max, above1")
    def score(t):
        return de00(lab(factor * (B + t*V), white), lab(factor * ref, white))

    rgb, spd, fitted = (score(t) for t in [0, opt, target])
    for name, err in zip(["RGB", "SPD", "XYZ"], (rgb, spd, fitted)):
        print(name, len(err), *[round(x, 5) for x in
              [err.mean(), np.median(err), np.percentile(err, 95), err.max()]],
              sum(err > 1))
    print("XYZ worse than RGB", sum(fitted > rgb))
    assert fitted.mean() < rgb.mean() < spd.mean()
    assert fitted.max() < 1 < rgb.max()
    assert (fitted > rgb).sum() == (22 if factor == 1 else 21)
    k = fitted.argmax()
    print("worst pair, RGB, XYZ", (i[k]+1)*2, (j[k]+1)*2, rgb[k], fitted[k])
print("ordered, unique, reduction percent", len(P)**2, len(H), 100*(1-len(H)/len(P)**2))
