import numpy as np

# Two spectral bands with opposite angular deviations, conserving integrated SPD.
w=np.arange(360.,831.)
trap=np.trapezoid if hasattr(np,'trapezoid') else np.trapz
def g(mu, left, right=None):
    width=left if right is None else np.where(w<mu,left,right)
    return np.exp(-.5*((w-mu)/width)**2)
cmf=np.array([1.056*g(599.8,37.9,31.)+.362*g(442.,16.,26.7)-.065*g(501.1,20.4,26.2),.821*g(568.8,46.9,40.5)+.286*g(530.9,16.3,31.1),1.217*g(437,11.8,36.)+.681*g(459,26,13.8)])
b=g(460,20); b/=trap(b,w)
r=g(610,40); r/=trap(r,w)
# L in W m^-2 sr^-1 nm^-1; coefficients are hypothetical.
B,R=.40,.60
h=lambda mu: .2*(mu*mu-.5)
def spd(mu): return B*(1+h(mu))*b+R*(1-h(mu))*r
def xyz(s): return np.array([trap(s*cmf[i],w) for i in range(3)])
def xy(s):
    v=xyz(s); return v[:2]/sum(v)
ref=spd(1.0); x0,y0=xy(ref)
print('Angle-dependent OLED model, normalized per-band hemispheric totals')
print('theta_deg x y delta_xy_from_normal Y_over_normal luminous_intensity_over_normal')
y0raw=xyz(ref)[1]
for deg in [0,30,45,60,75,85]:
    mu=np.cos(np.radians(deg)); s=spd(mu); x,y=xy(s); yy=xyz(s)[1]/y0raw
    print(f'{deg:3d} {x:.6f} {y:.6f} {np.linalg.norm(xy(s)-xy(ref)):.6f} {yy:.6f} {mu*yy:.6f}')
# Gauss-Legendre quadrature versus closed form, per spectral band.
nodes,weights=np.polynomial.legendre.leggauss(32)
mu=(nodes+1)/2; weights=weights/2
fplus=2*np.sum(weights*mu*(1+h(mu)))
fminus=2*np.sum(weights*mu*(1-h(mu)))
flux_num=2*np.pi*np.sum(weights*mu*np.array([xyz(spd(m))[1] for m in mu]))
flux_exact=np.pi*xyz(B*b+R*r)[1]
print(f'flux_factor_blue={fplus:.12f} flux_factor_red={fminus:.12f} relative_Y_flux_diff={abs(flux_num/flux_exact-1):.3e}')
print('normal_lambert_assumption_flux_over_actual=%.6f' % (np.pi*y0raw/flux_exact))
assert np.isclose(fplus,1) and np.isclose(fminus,1)
assert abs(flux_num/flux_exact-1)<1e-13
assert np.all(spd(0)>=0) and np.all(spd(1)>=0)
assert np.linalg.norm(xy(spd(0.5))-xy(ref))>0.01
print('assert: passed')

