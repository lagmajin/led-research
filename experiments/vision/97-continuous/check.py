"""Deterministic box-aperture test on a linear luminance ramp."""
import numpy as np

rng = np.random.default_rng(97)
# x uses one step of the staircase as the unit of projected distance.
x = (np.arange(32768) + 0.5) / 1024
L = 10 + x
Q = 10.5 + np.floor(x)
assert L.mean() == Q.mean() == 26
def response(y):
    return y / (y + 26)

# Independent numerical integration of the staircase by discrete subpixels.
prefix = np.r_[0, Q.cumsum()]
i = np.arange(2 * 1024, 30 * 1024)
z = i / 1024
ref = 10 + z
def primitive(t):
    u = t % 1
    return u * (1 - u) / 2

print("width  RMS_L  max_L  RMS_R  max_R")
for width in (0.25, 0.5, 1, 1.5, 2, 2.5):
    n = int(512 * width)
    avg = (prefix[i+n] - prefix[i-n]) / (2*n)
    e = avg - ref
    exact = (primitive(z+width/2) - primitive(z-width/2)) / width
    assert np.max(abs(e-exact)) < 1e-12
    r = response(avg) - response(ref)
    peak = np.max(abs(e))
    fraction = width % 1
    assert abs(peak - fraction*(1-fraction)/(2*width)) < 1e-12
    assert (np.max(abs(r)) == 0) == (fraction == 0)
    assert np.max(abs(r)) <= 26/(12+26)**2 * peak + 1e-12
    print(f"{width:.2f} {np.sqrt(np.mean(e*e)):.8f} {peak:.8f} "
          f"{np.sqrt(np.mean(r*r)):.8f} {np.max(abs(r)):.8f}")

probe = rng.uniform(2, 30, 4096)
assert np.max(abs(primitive(probe+0.5) - primitive(probe-0.5))) < 1e-14
