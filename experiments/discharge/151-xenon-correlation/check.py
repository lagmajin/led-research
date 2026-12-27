"""Adjacent correlation and integrated xenon flash uncertainty."""
import numpy as np

t = np.array([-4, -2, 2, 4, 10, 16, 20]) / 32
tau = np.array([0.1, 1.0])
p = np.array([0.45, 0.55])
e = np.exp(-np.maximum(t[:, None], 0) / tau)
m = np.c_[-np.diff(e, axis=0), np.diff(t), np.diff(t**2), np.diff(t**3), np.eye(6)[:, 1]]
w = np.linalg.solve(m.T, [1., 1., 0., 0., 0., 1.])
c = -np.diff(np.r_[0., w, 0.])
sd = np.linalg.norm(w) * 1e-4 / np.sqrt(3)
s = 2 * ((np.arange(128)[:, None] >> np.arange(7)) & 1) - 1
h = 50e-6


def F(u):
    return (-np.expm1(-np.maximum(u[..., None], 0) / tau)) @ p + .02*u + .02*u**2 + .01*u**3


a = c * (F(t+h) - F(t-h)) / 2
err = np.diff(F(t + h*s), axis=1) @ w - 1
assert np.max(abs(err - s@a)) < 1e-12 and abs(a.sum()) < 1e-12
lag = abs(np.subtract.outer(np.arange(7), np.arange(7)))
pairs = s[:, 1:] * s[:, :-1]


def markov(r):
    x = var = 0.
    for b in a:
        var += b*b + 2*b*r*x
        x = b + r*x
    return var


def verify(prob, R):
    assert abs(prob.sum()-1) < 1e-12 and prob.min() >= 0
    assert abs(prob@err) < 1e-12
    assert np.max(abs(s.T @ (prob[:, None]*s) - R)) < 1e-12
    var = a@R@a
    assert abs(prob@(err**2)-var) < 1e-14
    return np.sqrt(var + sd**2)


def test(r):
    mixture = (1-r)/128 + r*.5*(abs(s.sum(1)) == 7)
    chain = .5 * np.prod((1 + pairs*r)*.5, axis=1)
    common = verify(mixture, r+(1-r)*np.eye(7))
    serial = verify(chain, r**lag)
    assert abs(serial**2-sd**2-markov(r)) < 1e-14
    return common, serial


print("r mixture_pct chain_pct")
for r in [0., .25, .5, .6, .65, .7, .75, .8, .9, .95, 1.]:
    print(r, *(f"{100*x:.6f}" for x in test(r)))
grid = np.arange(1001)/1000
values = np.array([test(r) for r in grid])
for col in values.T:
    i = np.flatnonzero(col <= .01)[0]
    print("first pass and previous/current RMSE pct", grid[i], col[i-1:i+1]*100)
    assert np.all(col[i:] <= .01)

rng = np.random.default_rng(151)
r = .7
sign = np.where(rng.random((100000, 7)) < np.r_[.5, np.full(6, (1+r)/2)], 1, -1)
sample = np.cumprod(sign, axis=1)@a + rng.normal(0, sd, len(sign))
print("MC mean, SD pct", sample.mean()*100, sample.std()*100)
assert abs(sample.mean()) < .015*test(r)[1] and abs(sample.std()/test(r)[1]-1) < .01
assert test(.6)[0] > .01 > test(.6)[1]
