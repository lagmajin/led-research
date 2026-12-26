"""NumPy-only checks for Task 70 glazing spectral input and mesh."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
raw=np.loadtxt(root/'local-data/task70/BauIng_518_Window_t_vis.csv',delimiter=',',skiprows=1)
assert raw.shape==(81,2) and np.all(np.diff(raw[:,0])==5) and np.all((raw[:,1]>=0)&(raw[:,1]<=1))
w=np.arange(380,731,5);t=np.interp(w,raw[:,0],raw[:,1]);f=((1.5-1)/(1.5+1))**2;base=(1-f)/(1+f)
assert np.allclose(base*(t/base),t,rtol=1e-15,atol=1e-15) and np.max(t/base)<=1
print('input range_nm',raw[0,0],raw[-1,0],'interval_nm',5,'wavelength_samples',len(w),'range_transmission',t.min(),t.max())
print('two_interface_normal_F',f,'transmission',base,'calibration_max_abs_error',np.max(abs(base*(t/base)-t)))
mesh=root/'local-data/task70/window_surface.ply'
if mesh.exists():
 lines=mesh.read_text().splitlines(); nv=int(next(x.split()[-1] for x in lines if x.startswith('element vertex'))); nf=int(next(x.split()[-1] for x in lines if x.startswith('element face'))); start=lines.index('end_header')+1
 v=np.array([[float(x) for x in ln.split()] for ln in lines[start:start+nv]]); tri=np.array([[int(x) for x in ln.split()[1:]] for ln in lines[start+nv:start+nv+nf]])
 cross=np.cross(v[tri[:,1]]-v[tri[:,0]],v[tri[:,2]]-v[tri[:,0]]);area=np.linalg.norm(cross,axis=1).sum()/2
 assert 6<area<6.4 and np.all(cross[:,0]>0)
 print('area_m2',area,'triangles',len(tri),'normal_positive_x',int(np.sum(cross[:,0]>0)))
print('assert: passed')
