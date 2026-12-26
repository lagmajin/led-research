"""Movement of a narrow glint after a hypothetical ocular line spread."""
import numpy as np

rng = np.random.default_rng(100)
u = np.linspace(0, 1, 1001)  # fractional pitch
nearest = np.round(u)
print("max centroid shift (pitch), max extra variance (pitch^2)")
print(abs(nearest-u).max(), abs(((1-u)*0+u*1)-u).max(), (u*(1-u)).max())
print("sigma/pitch    nearest RMS/max     linear RMS/max   worst linear phase")
for s in (0.25, 0.5, 1.0, 2.0, 4.0):
    def corr(x):
        return np.exp(-0.25*(x/s)**2)

    near2 = 2*(1-corr(u-nearest))
    lin2 = (1 + (1-u)**2 + u**2 + 2*u*(1-u)*corr(1)
            - 2*((1-u)*corr(u)+u*corr(1-u)))
    assert min(lin2) > -1e-13
    lin2 = np.maximum(lin2, 0)
    print(f"{s:8.2f}", *(f"{v:.7f}" for e in (near2,lin2)
                           for v in np.sqrt([e.mean(), e.max()])),
          f"{u[lin2.argmax()]:.3f}")
    # Directly sampled line profiles verify both errors and spatial moments.
    x = np.arange(-40, 41, 1/128)[:, None]
    i = rng.integers(len(u), size=20)
    def g(c):
        return np.exp(-0.5*((x-c)/s)**2)
    ref = g(u[i])
    tent = (1-u[i])*g(0)+u[i]*g(1)
    center = (x*tent).sum(0)/tent.sum(0)
    variance = (((x-center)**2)*tent).sum(0)/tent.sum(0)
    assert np.max(abs(center-u[i])) < 1e-12
    assert np.max(abs(variance-s*s-u[i]*(1-u[i]))) < 1e-11
    for z, e in ((tent, lin2), (g(nearest[i]), near2)):
        numeric = ((z-ref)**2).sum(0)/(ref**2).sum(0)
        assert np.max(abs(numeric-e[i])) < 1e-12
    if s == 0.25:
        assert lin2.mean() > near2.mean() or (lin2>near2+1e-5).any()
    if s >= 1:
        assert lin2.mean() < near2.mean()
    if s == 0.25:
        j = np.argmax(lin2-near2)
        print("counterexample phase, nearest, linear", u[j], np.sqrt(near2[j]), np.sqrt(lin2[j]))
