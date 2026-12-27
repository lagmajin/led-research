"""Cancellation and paired sampling of a synthetic spatially graded OLED disc."""
import numpy as np

R=1.; H=1.; BETA=.8; N=256; TRIALS=4096
rng=np.random.default_rng(116)


def sample(n):
    r=R*np.sqrt(rng.random((TRIALS,n)))
    phi=2*np.pi*rng.random((TRIALS,n))
    return r*np.cos(phi),r*np.sin(phi)


def contribution(x,y,half,gradient=True):
    r2=x*x+y*y
    shading=H*H/(H*H+r2)**2
    brightness=1+BETA*x/R if gradient else 1.
    visible=(x>0) if half else 1.
    return np.pi*R*R*shading*brightness*visible


uniform=np.pi*R**2/(H**2+R**2)
correction=BETA/R*(2/np.pi)*(H*(H**2+R**2)*np.arctan(R/H)-H**2*R)/R**2
print('case exact_lx uniform_lx bias_percent independent_mean paired_mean independent_var paired_var var_ratio')
for half in (False,True):
    exact=uniform*(.5*(1+correction) if half else 1.)
    approximation=uniform*(.5 if half else 1.)
    xi,yi=sample(N); xp,yp=sample(N//2)
    independent=contribution(xi,yi,half).mean(axis=1)
    paired=(contribution(xp,yp,half)+contribution(-xp,-yp,half)).mean(axis=1)/2
    var_i=independent.var(ddof=1);var_p=paired.var(ddof=1)
    print(f'{"half" if half else "full":4s} {exact:.9f} {approximation:.9f} {(approximation/exact-1)*100:+.9f} {independent.mean():.9f} {paired.mean():.9f} {var_i:.9f} {var_p:.9f} {var_p/var_i:.9f}')
    assert abs(independent.mean()-exact)<6*np.sqrt(var_i/TRIALS)
    assert abs(paired.mean()-exact)<6*np.sqrt(var_p/TRIALS)
    if not half:
        assert np.max(np.abs(contribution(xp,yp,False)+contribution(-xp,-yp,False)-2*contribution(xp,yp,False,False)))<1e-12
    else:
        assert abs(approximation/exact-1)>.1
