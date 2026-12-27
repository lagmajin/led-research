"""Xenon flash reconstruction under a common fractional clock-period error."""
import numpy as np

rng = np.random.default_rng(148)
tau = np.array([.1, 1.])  # ms
energy = np.array([.45, .55])  # lx s
sigma = 1e-4 / np.sqrt(3)
ppm = np.arange(-10000, 10001, 10)
scale = 1 + ppm[:, None] * 1e-6


def weights(t, robust, clock=1.):
    v = np.maximum(t[:, None], 0) / tau
    a = -np.diff(np.exp(-clock * v), axis=0)
    background = np.stack([np.diff(t**j) / j for j in [1, 2, 3]], axis=1)
    m = np.c_[a, background, np.eye(len(t)-1)[:, 1]]
    if robust:
        m = np.c_[m, np.diff(v * np.exp(-v), axis=0)]
    target = np.r_[1., 1., 0., 0., 0., 1., np.zeros(m.shape[1]-6)]
    w = np.linalg.solve(m.T, target)
    assert np.allclose(m.T @ w, target, atol=1e-9, rtol=0)
    return w


def readings(t, s, delta):
    u = s * t
    f = -np.expm1(-np.maximum(u - delta, 0)[..., None] / tau) @ energy
    return np.diff(f + .02*u + .02*u**2 + .01*u**3, axis=-1)


print("method reads max_abs_bias_pct at_1000ppm_pct at_500ppm_pct sd_pct MCsd_pct")
for label, ticks in [('fixed', [-4,-2,2,4,10,16,20]),
                     ('tangent', [-4,-2,2,3,5,8,12,17,20])]:
    t = np.array(ticks) / 32
    w = weights(t, label == 'tangent')
    err = np.stack([readings(t,scale,d) @ w - 1 for d in [-.01,0,.01]])
    assert np.max(abs(err[:,ppm==0])) < 1e-9
    sd = np.linalg.norm(w)*sigma
    mc = rng.normal(0,sigma,(100000,len(w))) @ w
    assert abs(mc.mean()) < .015*sd and abs(mc.std()/sd-1) < .015
    b1,b2 = [err[1,ppm==x].item() for x in [1000,500]]
    print(label,len(w),*(f"{100*x:.9g}" for x in [abs(err).max(),b1,b2,sd,mc.std()]))
    if label == 'fixed':
        base = abs(err).max()
        base_sd = sd
        calibrated = [readings(t,s,.01) @ weights(t,False,s) - 1 for s in scale.ravel()[::10]]
        print("calibrated max_abs_bias_pct",100*np.max(np.abs(calibrated)))
        assert np.max(np.abs(calibrated)) < 1e-10
        worst_sd = max(np.linalg.norm(weights(t,False,s))*sigma for s in scale.ravel()[::10])
        print("calibrated max_sd_pct", 100*worst_sd)
        assert worst_sd < .007
        assert 1.98 < b1/b2 < 2.02
    else:
        assert 3.95 < b1/b2 < 4.05 and abs(err).max() < base and sd > 1000*base_sd
        print("sd ratio",sd/base_sd)
