"""Separate geometrically occluded RAW measurements from RGL BRDF residuals.

Input raw and processed BSDF are fixed-hash EPFL RGL data. The measured_fixed
plugin is the isolated Mitsuba 3.10 initialization fix built in the prior turn.
The RAW final tuple element is treated as an opaque code; its official meaning
is not assumed. RGL describes source/sensor shadowing within about 3 degrees in
https://rgl.s3.eu-central-1.amazonaws.com/media/papers/Dupuy2018Adaptive.pdf
"""
from pathlib import Path
import argparse,io,sys,tempfile,warnings
import numpy as np
from office_brdf_raw_check import RestrictedUnpickler,verified,raw_measurements,RAW_SHA,BSDF_SHA,RAW_NAME,BSDF_NAME
p=argparse.ArgumentParser();t=Path(tempfile.gettempdir());p.add_argument('--raw',type=Path,default=t/RAW_NAME);p.add_argument('--bsdf',type=Path,default=t/BSDF_NAME);p.add_argument('--plugin-root',type=Path,default=t/'office_brdf_normal_repro');p.add_argument('--save',type=Path);a=p.parse_args()
r=verified(a.raw,RAW_SHA,10_000_000);verified(a.bsdf,BSDF_SHA,8_000_000)
with warnings.catch_warnings():
 warnings.simplefilter('ignore');o=RestrictedUnpickler(io.BytesIO(r)).load()
records=[(k,v) for k,v in o.items() if isinstance(k,tuple) and k and k[0]=='spectra'];w,angles,values=raw_measurements(r)
assert len(records)==len(angles) and all(len(v)==6 for _,v in records)
code=np.asarray([v[5] for _,v in records]);z=np.deg2rad(angles);c=np.cos(z[:,1])*np.cos(z[:,3])+np.sin(z[:,1])*np.sin(z[:,3])*np.cos(z[:,0]-z[:,2]);sep=np.rad2deg(np.arccos(np.clip(c,-1,1)));blocked=sep<3;tag=code==6
print('RAW configurations',len(records),'separation_lt_3deg',blocked.sum(),'opaque_code_6',tag.sum(),'intersection',np.sum(blocked&tag))
assert blocked.sum()==16 and tag.sum()==16 and np.array_equal(blocked,tag)
idx=np.array([np.argmin(abs(w-t)) for t in (450,550,650,750)]);j=idx[-1];s=values[blocked,j];print(f'blocked_wavelength_nm {w[j]:.3f} min {s.min():.9f} median {np.median(s):.9f} max {s.max():.9f} negatives {np.sum(s<0)}')
near=(angles[:,1]==0)&(angles[:,3]>=10)&(angles[:,3]<30);v=values[near,j];print(f'normal_incidence_outgoing_10to30deg n {near.sum()} min {v.min():.9f} median {np.median(v):.9f} max {v.max():.9f}')
sys.path.insert(0,str(t/'mitsuba-rgltest'));import mitsuba as mi,drjit as dr
mi.set_variant('cuda_ad_spectral');mi.file_resolver().prepend(str(a.plugin_root.resolve()));bsdf=mi.load_dict({'type':'measured_fixed','filename':str(a.bsdf.resolve())})
si=mi.SurfaceInteraction3f();si.wi=mi.Vector3f(mi.Float(np.sin(z[:,1])*np.cos(z[:,0])),mi.Float(np.sin(z[:,1])*np.sin(z[:,0])),mi.Float(np.cos(z[:,1])));si.wavelengths=mi.Spectrum(*[mi.Float(float(w[i])) for i in idx]);wo=mi.Vector3f(mi.Float(np.sin(z[:,3])*np.cos(z[:,2])),mi.Float(np.sin(z[:,3])*np.sin(z[:,2])),mi.Float(np.cos(z[:,3])))
y=bsdf.eval(mi.BSDFContext(),si,wo);dr.eval(y);dr.sync_thread();pred=np.array(y,dtype=np.float64,copy=True);actual=values[:,idx].T
base=np.all(np.isfinite(actual),axis=0)&np.all(actual>1e-4,axis=0)&np.all(np.isfinite(pred),axis=0)&(angles[:,1]<85)&(angles[:,3]<85)
for label,m in [('all_positive',base),('dead_spot',base&blocked),('outside_dead_spot',base&~blocked)]:
 d=pred[:,m]-actual[:,m];rms=np.sqrt(np.mean(d*d)/np.mean(actual[:,m]**2));mx=np.max(abs(d));print(f'{label} n {m.sum()} relative_rmse {rms:.12f} max_abs {mx:.12f}')
assert (base&blocked).sum()==1
ix=np.flatnonzero(base&blocked)[0];print('max_residual_record',records[ix][0],'angles',angles[ix],'wavelength_nm',w[idx],'raw',actual[:,ix],'fixed_model',pred[:,ix])
assert np.max(np.abs(pred[:,ix]-actual[:,ix]))>.3
j700=int(np.argmin(abs(w-700)));zero=mi.SurfaceInteraction3f();zero.wi=mi.Vector3f(0,0,1);zero.wavelengths=mi.Spectrum(*[float(w[j700])]*4);p700=float(np.asarray(bsdf.eval(mi.BSDFContext(),zero,mi.Vector3f(0,0,1))).reshape(-1)[0]);raw700=float(values[ix,j700]);print(f'within_render_band wavelength_nm {w[j700]:.3f} raw {raw700:.9f} fixed_model {p700:.9f} difference {p700-raw700:.9f}')
assert raw700<0 and p700>0
print('The 3-degree criterion is an independent geometry-based exclusion; fitting values are not holdout data.')

if a.save:
 a.save.parent.mkdir(parents=True,exist_ok=True)
 np.savez_compressed(a.save,angles=angles,raw=actual,pred=pred,code=code,wavelengths=w[idx],raw_sha256=RAW_SHA,bsdf_sha256=BSDF_SHA,plugin="measured_fixed",variant="cuda_ad_spectral")
 print('snapshot_saved',a.save)
