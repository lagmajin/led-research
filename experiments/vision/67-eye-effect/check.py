from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent;root=here.parents[2]
c2=np.loadtxt(root/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')
c10=np.loadtxt(here/'CIE_xyz_1964_10deg.csv',delimiter=',');c10[:,1:]=np.nan_to_num(c10[:,1:],nan=0.)
w=np.arange(380.,781.,1.);q=np.ones(len(w));q[[0,-1]]=.5
cmf2=np.stack([np.interp(w,c2[:,0],c2[:,j]) for j in (1,2,3)],axis=1);cmf10=np.stack([np.interp(w,c10[:,0],c10[:,j]) for j in (1,2,3)],axis=1)
centers=np.array([450.,500.,560.,620.]);G=np.exp(-.5*((w[:,None]-centers)/10.)**2)
M=cmf2.T@(q[:,None]*G);_,singular,vt=np.linalg.svd(M,full_matrices=True);assert singular[-1]>0
n=vt[-1];n/=np.max(np.abs(n));n*=np.sign(n[-1]);assert np.max(np.abs(M@n))<1e-12
weights_plus=1+.9*n;weights_minus=1-.9*n;assert np.min(weights_plus)>0 and np.min(weights_minus)>0
spd_plus=G@weights_plus;spd_minus=G@weights_minus
normalizer=np.sum(q*spd_plus*cmf2[:,1]);spd_plus/=normalizer;spd_minus/=normalizer
integrate=lambda s,c:np.sum((q*s)[:,None]*c,axis=0)
xy=lambda x:x[:2]/x.sum()
def uv(x):return np.array([4*x[0],9*x[1]])/(x[0]+15*x[1]+3*x[2])
a2=integrate(spd_plus,cmf2);b2=integrate(spd_minus,cmf2);a10=integrate(spd_plus,cmf10);b10=integrate(spd_minus,cmf10)
assert np.max(np.abs(a2-b2))<1e-12 and np.all(spd_plus>=0) and np.all(spd_minus>=0)
distance=np.linalg.norm(uv(a10)-uv(b10));assert distance>.01
print('null_coefficients',*[f'{x:.9f}' for x in n]);print('source observer X Y Z x y u_prime v_prime')
for name,z in [('plus_2deg',a2),('minus_2deg',b2),('plus_10deg',a10),('minus_10deg',b10)]:print(name,*[f'{x:.9f}' for x in (*z,*xy(z),*uv(z))])
print(f'2deg_max_xyz_difference={np.max(np.abs(a2-b2)):.12e} 10deg_uv_distance={distance:.9f} SPD_500_plus={spd_plus[120]:.9f} SPD_500_minus={spd_minus[120]:.9f}')
# Fixed-seed Monte Carlo independently checks one of the linear integrations.
rng=np.random.default_rng(67067);N=300000;weights=spd_plus*q;sel=rng.choice(len(w),size=N,p=weights/weights.sum());samples=weights.sum()*cmf10[sel];mean=samples.mean(axis=0);se=samples.std(axis=0,ddof=1)/np.sqrt(N)
assert np.all(np.abs(mean-a10)<6*se)
print('mc_10deg_XYZ',*[f'{x:.9f}' for x in mean],'stderr',*[f'{x:.9f}' for x in se],f'N={N}', 'seed=67067')
print('assert: passed')
