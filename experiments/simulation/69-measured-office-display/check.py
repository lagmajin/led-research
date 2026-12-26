"""Standalone tests for display response and optional prior FHD clipping."""
from pathlib import Path
import numpy as np
rng=np.random.default_rng(69069)
x=np.exp(rng.uniform(-8,8,(100000,3)))
y=x@np.array([.2126,.7152,.0722]); t=x/(1+y[:,None]); t/=np.maximum(1,t.max(axis=1,keepdims=True))
assert np.isfinite(t).all() and t.min()>=0 and t.max()<=1
assert np.allclose(t/t[:,0,None],x/x[:,0,None],rtol=1e-12,atol=1e-12)
g=np.array([0.,.18,.5,1.,2.,8.,100.]); q=g/(1+g)
assert np.all(np.diff(q)>0)
print('scene_linear clip shoulder srgb_shoulder')
for v,z in zip(g,q): print(f'{v:.2f} {min(v,1):.9f} {z:.9f} {(12.92*z if z<=.0031308 else 1.055*z**(1/2.4)-.055):.9f}')
print('random_samples 100000 seed 69069 gamut and RGB ratio: passed')
p=Path(__file__).resolve().parents[3]/'renderer/output-fhd160-8192-seed650/room_linear.npy'
if p.exists():
 a=np.load(p,mmap_mode='r'); m=np.max(a,axis=2)>1.e-6
 for e in (4,8): print(f'exposure={e} pixels={m.sum()} clip_any_percent={100*np.mean(np.any(a[m]*e>1,axis=1)):.9f}')

# Exercise the actual renderer transform in addition to the independent equation.
import importlib.util
module_path=Path(__file__).resolve().parents[3]/'renderer/display_transform.py'
spec=importlib.util.spec_from_file_location('display_transform',module_path)
mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
assert np.allclose(mod.transform(x),t,rtol=1e-12,atol=1e-12)
assert np.allclose(mod.transform(np.repeat(g[:,None],3,axis=1))[:,0],q)
assert np.allclose(mod.srgb_encode(np.array([0.,1.])),[0.,1.])
print('renderer transform independently verified: passed')
root=Path(__file__).resolve().parents[3]
data=root/'renderer/local-data/task70'
if data.exists():
 for name in ('ceiling','chairs','couch','cupboard','desk_legs','desk','door','floor','walls','monitors','frame'):
  a=np.loadtxt(data/('T70_office_'+name+'.csv'),delimiter=',',skiprows=1)
  assert a.shape==(36,2) and np.all(np.diff(a[:,0])==10) and np.all((a[:,1]>=0)&(a[:,1]<=1))
 print('task70: 11 spectra, 380–730 nm, 10 nm grid: passed')
base=root/'renderer'
files=[base/'output-task70-office/room_linear.npy']+[base/f'output-task70-office-seed{i}/room_linear.npy' for i in (43,44,45)]
if all(f.exists() for f in files):
 k=np.array([.2126,.7152,.0722]); lum=[np.load(f).astype(np.float64)@k for f in files]
 a=(lum[0]+lum[1])/2;b=(lum[2]+lum[3])/2;mid=(a+b)/2;d=a-b;m=mid>1e-4
 rmse=np.sqrt(np.mean(d[m]**2))
 print('office independent groups 4096 spp each rmse',f'{rmse:.9f}','rmse_over_mean_percent',f'{100*rmse/np.mean(mid[m]):.6f}','pixels',m.sum())
 print('office abs difference p50 p95 p99',*(f'{v:.9f}' for v in np.percentile(np.abs(d[m]),[50,95,99])))
 assert np.isfinite(rmse) and rmse>0
