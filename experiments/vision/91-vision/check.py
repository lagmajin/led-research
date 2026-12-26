"""How much does a bright parallel return tube fill a dark gap?"""
import numpy as np


def kernel(sigma):
    x = np.arange(-4*sigma, 4*sigma+1)
    g = np.exp(-.5*(x/sigma)**2)
    return x, g/g.sum()


def compress(x):
    return x/(1+x)


kernels = [(w, *kernel(s)) for w,s in ((.028,4),(.017,15),(.010,50))]
axis = np.arange(-200, 201)
X, Y = np.meshgrid(axis, axis)
full = np.zeros(X.shape)
for w,x,g in kernels:
    r = len(x)//2
    full[200-r:201+r,200-r:201+r] += w*np.outer(g,g)
full[200,200] += .945
assert abs(full.sum()-1) < 1e-14

# Compute at just one pixel by exploiting the separability of both stripes.
def signals(gap, separation):
    own = adjacent = 0.
    for w,x,g in kernels:
        own += w*g[abs(x) <= 2].sum()*g[abs(x)>gap//2].sum()
        adjacent += w*g[abs(x-separation)<=2].sum()
    mask = ((abs(Y)<=2) & (abs(X)>gap//2)) | (abs(Y-separation)<=2)
    assert np.isclose(full[mask].sum(), own+adjacent, rtol=0, atol=2e-16)
    return own, adjacent


print("gap_px sep_px own_linear adjacent_linear isolated_display paired_display error_pct")
errors = []
for gap in (3,9,17,33):
    for sep in (7,14,28):
        own, adj = signals(gap, sep)
        d0, d1 = compress(50*own), compress(50*(own+adj))
        error = 100*(1-d0/d1)
        assert np.isclose(error,100*adj/((own+adj)*(1+50*own)))
        errors.append(error)
        print(f"{gap} {sep} {own:.8f} {adj:.8f} {d0:.6f} {d1:.6f} {error:.6f}")
assert min(errors) < 10 < max(errors)
assert signals(33, 203)[1] == 0
assert np.all(np.diff(np.reshape(errors,(4,3)),axis=0)>0)
assert np.all(np.diff(np.reshape(errors,(4,3)),axis=1)<0)
print(f"median_pct {np.median(errors):.6f} max_pct {max(errors):.6f}")
