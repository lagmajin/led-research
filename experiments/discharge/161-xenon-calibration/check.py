"""Synthetic 6-pair xenon test with calibrated reference detector."""
import numpy as np


def pmf(p):
    a = np.zeros((513, 513))
    a[0, 0] = 1
    for n in range(512):
        a[n + 1] = a[n] * (1 - p)
        a[n + 1, 1:] += a[n, :-1] * p
    assert np.max(abs(a.sum(1) - 1)) < 2e-13
    return a


def score(x, y, k):
    a = np.zeros(5*k + 1)
    b = np.zeros(4*(512-k) + 1)
    a[::5], b[::4] = x[k, :k+1], y[512-k, :513-k]
    return np.convolve(a, b).cumsum()


alpha = 0.05 - 1e-10
q, u = 0.1081754932, 0.286018
assert pmf(u)[64, :13].sum() < alpha
C = pmf(0.1)[64, :13].sum()
br, bo = pmf(q*0.85), pmf(q*(0.95-u))
gr, go = pmf(0.05), pmf(0.0425)
tests = []
for k in range(513):
    bad = score(br, bo, k)
    t = np.flatnonzero(bad <= alpha)[-1]
    tests.append((k, t, bad[t], C*score(gr, go, k)[t]))
R = pmf(0.15).cumsum(1)
G = gr.cumsum(1)
options = []
print("n limit ref_bound ref_good best_six_good_bound")
for n in range(1, 513):
    ok = np.flatnonzero(R[n] <= alpha)
    if not ok.size:
        continue
    h = ok[-1]
    p = G[n, h]
    valid = [a for a in tests if (a[-1]*p)**6 >= 0.8]
    if n in (19, 64, 128, 192, 256):
        print(n, h, R[n,h], p, max((a[-1]*p)**6 for a in tests))
    if valid:
        k, t, bound, g = valid[0]
        options.append((k+n, n, h, k, t, R[n,h], p, bound, (g*p)**6))
print("minimum n", options[0])
print("minimum total", min(options))
print("ideal n=0", tests[394][-1]**6)
assert options[0][:5] == (617,134,13,483,178)
cost,n,h,k,t,r,p,b,power = min(options)
assert (cost,n,h,k,t) == (579,158,16,421,169)
assert max(r,b) < 0.05
full = next(x[1]+512 for x in options if (x[6]*tests[512][-1])**6 >= 0.80)
print("full, savings, percent, flashes", full, full-cost, 100*(full-cost)/full, 512+n, full)
assert full == 646
rng = np.random.default_rng(161)
shape = (100000,6)
S = 5*rng.binomial(k,0.05,shape)+4*rng.binomial(512-k,0.0425,shape)
mc = ((S.max(1)<=t) & (rng.binomial(n,0.05,shape).max(1)<=h)
      & (rng.binomial(64,0.1,shape).max(1)<=12)).mean()
sd = np.sqrt(power*(1-power)/shape[0])
print("MC, SD",mc,sd)
assert abs(mc-power)<5*sd
broken = min(0.80, pmf(0.27)[64,:13].sum(),
             score(pmf(0.11*0.8),pmf(0.11*0.68),k)[t])
print("clustered calibration false pass", broken)
assert broken>0.05
