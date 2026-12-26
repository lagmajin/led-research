import numpy as np

# 仮想的なネオン風の四つのデルタ線。単位は放射束 W。
lam = np.array([585.25, 603.00, 640.22, 703.24])
power = np.array([0.25, 0.25, 0.30, 0.20])

def gauss(mu, left, right):
    width = np.where(lam < mu, left, right)
    return np.exp(-0.5 * ((lam - mu) / width) ** 2)

# CIE 1931 2° Wyman 解析近似。公式表の代わりに用いる。
cmf = np.stack([
    1.056 * gauss(599.8, 37.9, 31.0) + 0.362 * gauss(442.0, 16.0, 26.7)
    - 0.065 * gauss(501.1, 20.4, 26.2),
    0.821 * gauss(568.8, 46.9, 40.5) + 0.286 * gauss(530.9, 16.3, 31.1),
    1.217 * gauss(437.0, 11.8, 36.0) + 0.681 * gauss(459.0, 26.0, 13.8),
], axis=1)

full = power @ cmf
full_xy = full[:2] / full.sum()
print('cutoff_nm retained_radiant_W retained_luminous_lm x y xy_distance missing_Y_bound missing_luminous_pct')
for cutoff in (600, 620, 660, 700, 720):
    keep = lam <= cutoff
    val = power[keep] @ cmf[keep]
    missing = power[~keep] @ cmf[~keep]
    xy = val[:2] / val.sum()
    bound = (power[~keep].sum() * cmf[~keep, 1].max()) if np.any(~keep) else 0.0
    assert np.allclose(full, val + missing, rtol=1e-14, atol=1e-14)
    assert missing[1] <= bound + 1e-14
    print(f'{cutoff:d} {power[keep].sum():.6f} {683*val[1]:.6f} '
          f'{xy[0]:.6f} {xy[1]:.6f} {np.linalg.norm(xy-full_xy):.6f} {bound:.6f} '
          f'{100*missing[1]/full[1]:.6f}')

assert power[lam > 700].sum() > 0.19
assert ((power[lam > 700] @ cmf[lam > 700, 1]) / full[1]) < 0.01
print('assert: passed')
