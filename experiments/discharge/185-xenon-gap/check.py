"""Groupwise lower probabilities for a xenon flash delay test."""

import numpy as np

rng = np.random.default_rng(185)
n, budget = 262144, 2750000
alpha = 0.000415
delta = alpha / 10
time = (np.arange(16) + 0.5) / 16
z = np.exp(-2j * np.pi * np.arange(n // 2 + 1) / (n + 2))


def q(p, b):
    a = 0.05 + 0.9 * b
    return (1 + p) * a / (1 + p * a)


def dist(prob):
    prod = np.ones_like(z)
    rates, sizes = np.unique(prob, return_counts=True)
    for u, count in zip(rates, sizes):
        prod *= (1 + u * (z - 1)) ** (count * (n // 16))
    mass = np.fft.irfft(prod, n + 2)
    assert abs(mass.sum() - 1) < 1e-10 and abs(mass[mass < 0].sum()) < 1e-8
    return np.cumsum(mass)


def binom(u):
    k = np.arange(1, n + 1)
    logs = np.r_[0, np.cumsum(np.log((n + 1 - k) / k) + np.log(u / (1 - u)))]
    pmf = np.exp(logs - logs.max())
    return np.cumsum(pmf / pmf.sum())


flat = binom(q(0.60, 0.5))
assert np.max(abs(flat - dist(np.full(16, q(0.60, 0.5)))[: n + 1])) < 1e-8

r = np.sqrt(-np.log(delta) / (2 * budget))


def cutoff(distance):
    tail = dist(q(0.64, 0.5 - r - 0.002 * distance))
    k = np.flatnonzero(tail >= alpha - delta - 1e-8)[0] - 1
    assert tail[k] + 1e-8 < alpha - delta < tail[k + 1]
    return k, tail[k] + delta + 1e-8


print("wait split mean_distance cutoff bound flat")
for wait in [0,1/16,0.25,0.5,1,1.25]:
    k=np.arange(16)
    left=.125+(k+.5)/16
    right=left+wait
    order=np.argsort(np.r_[left,right],kind="stable")[:16]
    j=int(sum(order<16))
    best=np.sort(np.r_[left,right])[0:16]
    assert j==min(16,int(np.floor(8+8*wait+.5)))
    for split in range(17):
        d=np.sort(np.r_[left[:split],right[:16-split]])
        assert np.all(best<=d)
        if split==j: assert np.array_equal(d,best)
    for split in sorted({8,j}):
        d=np.r_[left[:split],right[:16-split]]
        threshold,bound=cutoff(d)
        if split==8: baseline=threshold
        assert threshold>=baseline and bound<alpha
        print(wait,split,d.mean(),threshold,f"{bound:.8f}",f"{flat[threshold]:.7f}")
    if wait==0: reference=threshold
    if wait==.5: assert threshold>baseline
    if wait>=1:
        assert threshold==161428
        p=q(.64,.5-r-.002*d)
        if wait==1:
            tail=dist(p)[reference]
            print("ignoring wait",tail)
            assert tail>alpha
mc=(rng.binomial(n,q(.60,.5),200000)<=threshold).mean()
print("MC",mc)
assert abs(mc-flat[threshold])<.005
