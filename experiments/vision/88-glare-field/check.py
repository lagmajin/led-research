"""Angular half-maximum contours under rectilinear projection."""
import numpy as np

np.random.seed(88)  # deterministic angular grid, no stochastic integration
f = 960 / np.tan(np.deg2rad(36))
h = np.deg2rad(1.0)
r = f * np.tan(h)
phi = np.arange(4096) * (2*np.pi / 4096)
print("off_deg center_px inward_px outward_px vertical_px median_abs_pct max_abs_pct")
for angle in [0, 10, 20, 30, 34]:
    t = np.deg2rad(angle)
    a = np.array([np.sin(t), 0, np.cos(t)])
    b = np.array([np.cos(t), 0, -np.sin(t)])
    c = np.array([0, 1, 0])
    rays = a*np.cos(h) + np.sin(h)*(np.cos(phi[:, None])*b + np.sin(phi[:, None])*c)
    assert np.allclose(rays @ a, np.cos(h), atol=1e-14, rtol=0)
    xy = f*rays[:, :2]/rays[:, 2:]
    assert np.max(abs(xy), axis=0)[0] < 960 and np.max(abs(xy[:, 1])) < 540
    distance = np.linalg.norm(xy - [f*np.tan(t), 0], axis=1)
    analytical = f*np.array([np.tan(t)-np.tan(t-h), np.tan(t+h)-np.tan(t),
                              np.tan(h)/np.cos(t)])
    np.testing.assert_allclose(distance[[2048, 0, 1024]], analytical, rtol=1e-12)
    error = 100*np.abs(r/distance-1)
    if angle == 0:
        assert error.max() < 1e-10
    if angle == 34:
        assert error.max() > 31
    print(angle, *(f"{x:.4f}" for x in [r, *analytical, np.median(error), error.max()]))
