from pathlib import Path
import numpy as np

data=np.loadtxt(Path(__file__).with_name('osram_18w_840_temperature.csv'),delimiter=',',skiprows=1)
w=data[:,0]; temps=np.array([5.,10.,15.,20.,22.,25.,30.,35.]); e=data[:,1:]
assert data.shape==(1775,9) and np.all(np.diff(w)>0) and np.all(e>=0)
mask=(w>=360)&(w<=830); lam=w[mask]; e=e[mask]
def g(mu,lo,hi=None):
    s=lo if hi is None else np.where(lam<mu,lo,hi)
    return np.exp(-0.5*((lam-mu)/s)**2)
cmf=np.array([1.056*g(599.8,37.9,31)+0.362*g(442,16,26.7)-0.065*g(501.1,20.4,26.2),
              0.821*g(568.8,46.9,40.5)+0.286*g(530.9,16.3,31.1),
              1.217*g(437,11.8,36)+0.681*g(459,26,13.8)])
def xyz(s): return np.trapezoid(s[:,None]*cmf.T,lam,axis=0)
def xy(v): return v[:2]/v.sum()
def uv(v):
    x,y=xy(v); den=-2*x+12*y+3
    return np.array([4*x/den,9*y/den])
def energy(s): return np.trapezoid(s,lam)
def interp(t):
    lo,hi=(0,3) if t<20 else (3,7)
    a=(t-temps[lo])/(temps[hi]-temps[lo])
    return (1-a)*e[:,lo]+a*e[:,hi]
ref=xyz(e[:,3]); total=energy(e[:,3]); rows=[]
print('MEASURED FLUORESCENT ASSEMBLY: air_C irradiance_W_m2 illuminance_lux x y model_lux_error_pct model_duv grey_lux_error_pct grey_duv')
for j,t in enumerate(temps):
    true=xyz(e[:,j]); model=xyz(interp(t)); grey=xyz(e[:,3]*energy(e[:,j])/total)
    x,y=xy(true)
    row=(int(t),energy(e[:,j]),683*true[1],x,y,100*(model[1]/true[1]-1),np.linalg.norm(uv(model)-uv(true)),100*(grey[1]/true[1]-1),np.linalg.norm(uv(grey)-uv(true)))
    rows.append(row)
    print('%d %.6f %.3f %.6f %.6f %+.3f %.6f %+.3f %.6f'%row)
    if j in (0,3,7): assert np.allclose(interp(t),e[:,j])
v=np.array(rows)[[1,2,4,5,6]]
print('VALIDATION_MAX model_abs_lux_error_pct=%.3f model_duv=%.6f grey_abs_lux_error_pct=%.3f grey_duv=%.6f'%(
    np.max(abs(v[:,5])),np.max(v[:,6]),np.max(abs(v[:,7])),np.max(v[:,8])))
assert np.max(abs(v[:,5]))<20 and np.max(v[:,6])<0.02
assert np.max(v[:,8])>0.001
print('assert: passed')
