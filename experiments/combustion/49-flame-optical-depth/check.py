import numpy as np

# 1800 K emitting isothermal slab; line of sight normal to slab.
w=np.arange(360.,831.)
trap=np.trapezoid if hasattr(np,'trapezoid') else np.trapz
h=6.62607015e-34;c=299792458.;kb=1.380649e-23;T=1800.
lam=w*1e-9
B=2*h*c*c/(lam**5*np.expm1(h*c/(lam*kb*T)))
def g(mu,lo,hi):
    return np.exp(-.5*((w-mu)/np.where(w<mu,lo,hi))**2)
cmf=np.array([1.056*g(599.8,37.9,31)+.362*g(442,16,26.7)-.065*g(501.1,20.4,26.2),
              .821*g(568.8,46.9,40.5)+.286*g(530.9,16.3,31.1),
              1.217*g(437,11.8,36)+.681*g(459,26,13.8)])
def xyz(spd): return np.array([trap(spd*row,w) for row in cmf])
def xy(v): return v[:2]/v.sum()
base=xyz(B)
print('Isothermal 1800 K slab; tau(lambda)=tau550*550/lambda; 360-830 nm')
print('tau550 x y rel_Y rel_visible_rad gray_delta_xy thin_Y_over_exact')
for t in [.01,.1,.5,1,2,5,10]:
    depth=t*550/w
    spectrum=B*(-np.expm1(-depth)); X=xyz(spectrum)
    thin=xyz(B*depth)
    rel=X[1]/base[1]
    rad=trap(spectrum,w)/trap(B,w)
    diff=np.linalg.norm(xy(X)-xy(base))
    print(f'{t:5.2f} {xy(X)[0]:.6f} {xy(X)[1]:.6f} {rel:.6f} {rad:.6f} {diff:.6f} {thin[1]/X[1]:.6f}')
    assert 0<rel<1 and 0<rad<1 and thin[1]>=X[1]
    assert abs(xy(base*rel)[0]-xy(base)[0])<1e-15
    # independent midpoint integration of transfer equation along unit slab
    z=(np.arange(20000)+.5)/20000
    numeric=np.mean(depth[:,None]*np.exp(-depth[:,None]*z),axis=1)
    assert np.max(np.abs(numeric+np.expm1(-depth)))<1e-6
print('assert: passed')
