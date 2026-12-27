"""Integer-cycle exposure of a moving point behind a knife edge."""
import numpy as np

rng = np.random.default_rng(127)
D, a, A = 0.6, 0.3, 0.005
B = A*(D-a)/a
m = 0.6
y = np.r_[0., -B, B, rng.uniform(-B, B, 1024)][:, None]
u = y[:, 0]/B
w = 0.5 + np.arcsin(u)/np.pi
N = 32768
t = 2*np.pi*(np.arange(N)+0.5)/N
s = A*np.sin(t)
print("phase_deg center_pct unweighted_p95_pp max_pp quadrature_max_pp geometry_max_pp")
phases = np.array([0, 45, 90, 135, 180])
I = 1+m*np.sin(t[:, None]+np.deg2rad(phases))
assert np.allclose(I.mean(axis=0), 1.)
simple, physical = [], []
for yy in np.array_split(y, 41):
    V = (D-a)*s+a*yy > 0
    G = D/(D*D+(yy-s)**2)**1.5
    simple.extend(V@I/N)
    physical.extend(((G*V)@I)/(G@I))
for phase, numeric, full in zip(phases, np.array(simple).T, np.array(physical).T):
    phi = np.deg2rad(phase)
    exact = w + m*np.cos(phi)*np.sqrt(1-u*u)/np.pi
    err = abs(exact-w)
    quad = np.max(abs(numeric-exact))
    geom = np.max(abs(full-numeric))
    bound = (1+((A+B)/D)**2)**1.5-1
    assert np.isclose(err.max(), m*abs(np.cos(phi))/np.pi)
    assert np.allclose(exact[1:3], [0., 1.])
    assert quad < 2/N and geom <= bound
    print(phase, *(f'{100*z:.6f}' for z in (
        exact[0], np.percentile(err[3:], 95), err.max(), quad, geom)))
print(f"geometry bound {100*bound:.6f} pp")
