"""Finite-width, infinitely long OLED strip with a linear radiance gradient."""
import numpy as np

seed = 112
rng = np.random.default_rng(seed)
R = 0.30              # strip half-width in metres
EPS = 0.60            # assumed bounded linear contrast
n = 320
nodes, weights = np.polynomial.legendre.leggauss(n)
x = R * nodes
wx = R * weights

def antiderivatives(z, h):
    d = np.sqrt(h*h+z*z)
    return z/d, -h*h/d

def analytic(x0, h, eps):
    z0, z1 = -R-x0, R-x0
    f0, g0 = antiderivatives(z0, h)
    f1, g1 = antiderivatives(z1, h)
    integral = f1-f0
    moment = x0*integral+g1-g0
    return (np.pi/2)*(integral+eps*moment/R)

def numerical(x0, h, eps):
    t = (np.pi/2)*nodes
    wt = (np.pi/2)*weights
    y = h*np.tan(t)
    jac = h/(np.cos(t)**2)
    kernel = h*h/(h*h+(x[:,None]-x0)**2+y[None,:]**2)**2
    rho = 1+eps*x/R
    return np.sum(kernel*rho[:,None]*wx[:,None]*(wt*jac)[None,:])

print('h_over_R x0_over_R uniform_E gradient_E relative_change_percent')
for h_ratio in (.5,1.,2.,5.,10.):
    for x_ratio in (-1.,0.,1.):
        h = h_ratio*R
        x0 = x_ratio*R
        base = analytic(x0,h,0)
        result = analytic(x0,h,EPS)
        num = numerical(x0,h,EPS)
        assert abs(result-num) < 2e-11
        print(f'{h_ratio:.1f} {x_ratio:+.1f} {base:.8f} {result:.8f} {100*(result/base-1):+.6f}')
        if x_ratio == 0:
            assert np.isclose(result,base,rtol=0,atol=1e-14)
        elif x_ratio < 0:
            assert result < base
        else:
            assert result > base

# Antisymmetry and convergence are independently checked on seeded settings.
for _ in range(20):
    h = R*rng.uniform(.5,8)
    x0 = R*rng.uniform(0,1.5)
    upper = analytic(x0,h,EPS)
    lower = analytic(-x0,h,EPS)
    assert abs(upper+lower-2*analytic(x0,h,0)) < 1e-12
    assert abs(upper-numerical(x0,h,EPS)) < 2e-11

# Integrated emitted flux per unit length remains unchanged.
assert abs(np.sum((1+EPS*x/R)*wx)/(2*R)-1)<1e-14
print('gradient_flux_ratio',f'{np.sum((1+EPS*x/R)*wx)/(2*R):.12f}')
