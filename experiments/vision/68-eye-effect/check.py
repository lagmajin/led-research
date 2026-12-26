import numpy as np

# Centered phenomenological Stiles-Crawford intensity efficiency, rho in mm^-2.
rho=.05;alpha=np.log(10)*rho
def area(d):
 r=d/2;return np.pi*(-np.expm1(-alpha*r*r))/alpha
def shifted_quad(d,offset):
 r,w=np.polynomial.legendre.leggauss(200);R=d/2;r=(r+1)*R/2;w=w*R/2;phi=(np.arange(512)+.5)*2*np.pi/512
 rr,pp=np.meshgrid(r,phi,indexing='ij');r2=rr**2+offset**2-2*rr*offset*np.cos(pp)
 return np.sum(np.exp(-alpha*r2)*rr*w[:,None])*2*np.pi/len(phi)

rng=np.random.default_rng(68068); N=300000;diameters=[2.,4.,6.,8.];base=area(2.)
print('diam_mm geometric_mm2 effective_mm2 eff_over_geometric gain_vs_2mm geometric_gain_vs_2mm')
for d in diameters:
 g=np.pi*(d/2)**2;a=area(d);q=shifted_quad(d,0);assert abs(a-q)<1e-11
 print(f'{d:7.1f} {g:13.9f} {a:13.9f} {a/g:18.9f} {a/base:14.9f} {g/np.pi:22.9f}')
print('diam_mm offset_mm effective_quad_mm2 mc_mm2 stderr_mm2')
for d in [4.,8.]:
 for off in [0.,1.]:
  u=rng.random(N);v=rng.random(N);rr=d/2*np.sqrt(u);phi=2*np.pi*v;z=np.exp(-alpha*(rr*rr+off*off-2*rr*off*np.cos(phi)));geom=np.pi*(d/2)**2;avg=geom*z.mean();err=geom*z.std(ddof=1)/np.sqrt(N);q=shifted_quad(d,off)
  assert abs(avg-q)<5*err+1e-10;print(f'{d:7.1f} {off:9.1f} {q:18.9f} {avg:10.9f} {err:10.9f}')
for r in (0.,1.,3.,4.): print(f'r_mm={r:.1f} relative_efficiency={np.exp(-alpha*r*r):.9f}')
print(f'gain_8_vs_4_effective={area(8)/area(4):.9f} geometric=4.000000000 relative_overestimate_percent={(4/(area(8)/area(4))-1)*100:.9f}')
for d in (4.,8.): print(f'offset1_diam{d:.0f}_relative_percent={(shifted_quad(d,1)/area(d)-1)*100:.9f}')
print(f'asymptotic_effective_area_mm2={np.pi/alpha:.9f} samples={N} seed=68068')
print('assert: passed')
