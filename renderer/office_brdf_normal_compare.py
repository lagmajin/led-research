"""Reproduce and test isotropic measured-BRDF initialization in isolated processes.

Dependencies: local Mitsuba 3.10 spectral and SHA-verified RGL raw/BSDF (same
inputs as office_brdf_raw_check.py). --plugin measured_fixed requires the
separately built plugin in --plugin-root/plugins/measured_fixed.dll.
The fixed source changes only `int m_reduction;` to `int m_reduction = 1;`.
Input data are the measurements used for the fitted model, not a holdout.
"""
from pathlib import Path
import argparse, hashlib, sys, tempfile
import numpy as np
from office_brdf_raw_check import verified, raw_measurements, RAW_SHA, BSDF_SHA, RAW_NAME, BSDF_NAME
p=argparse.ArgumentParser(); p.add_argument('--variant',default='cuda_ad_spectral');p.add_argument('--plugin',choices=('measured','measured_fixed'),default='measured');p.add_argument('--plugin-root',type=Path,default=Path(tempfile.gettempdir())/'office_brdf_normal_repro');p.add_argument('--save',type=Path);p.add_argument('--epsilon-deg',type=float,default=0.)
a=p.parse_args();tmp=Path(tempfile.gettempdir());sys.path.insert(0,str(tmp/'mitsuba-rgltest'))
import mitsuba as mi, drjit as dr
mi.set_variant(a.variant)
if a.plugin=='measured_fixed': mi.file_resolver().prepend(str(a.plugin_root))
w,angles,raw=raw_measurements(verified(tmp/RAW_NAME,RAW_SHA,10_000_000));verified(tmp/BSDF_NAME,BSDF_SHA,8_000_000)
ang=angles.copy();ang[ang[:,1]==0,1]=a.epsilon_deg;rad=np.deg2rad(ang)
si=mi.SurfaceInteraction3f();si.wi=mi.Vector3f(mi.Float(np.sin(rad[:,1])*np.cos(rad[:,0])),mi.Float(np.sin(rad[:,1])*np.sin(rad[:,0])),mi.Float(np.cos(rad[:,1])))
wo=mi.Vector3f(mi.Float(np.sin(rad[:,3])*np.cos(rad[:,2])),mi.Float(np.sin(rad[:,3])*np.sin(rad[:,2])),mi.Float(np.cos(rad[:,3])))
idx=np.array([np.argmin(abs(w-wv)) for wv in (450,550,650,750)]);si.wavelengths=mi.Spectrum(*[mi.Float(float(w[j])) for j in idx]);b=mi.load_dict({'type':a.plugin,'filename':str(tmp/BSDF_NAME)})
y=b.eval(mi.BSDFContext(),si,wo);dr.eval(y);dr.sync_thread();pred=np.array(y,dtype=np.float64,copy=True);values=raw[:,idx].T
base=np.all(np.isfinite(values),axis=0)&np.all(values>1e-4,axis=0)&np.all(np.isfinite(pred),axis=0)&(angles[:,1]<85)&(angles[:,3]<85)
normal=angles[:,1]==0
print('plugin',a.plugin,'variant',a.variant,'epsilon_deg',a.epsilon_deg,'sha256_input',hashlib.sha256(angles.tobytes()+values.tobytes()).hexdigest())
for label,mask in [('all',base),('normal_incident',base&normal),('non_normal_incident',base&~normal)]:
 d=pred[:,mask]-values[:,mask];print(label,'count',mask.sum(),'relative_rmse',np.sqrt(np.mean(d*d)/np.mean(values[:,mask]**2)),'max_abs',np.max(abs(d)))
print('prediction_sha256',hashlib.sha256(pred.tobytes()).hexdigest())
if a.save is not None:np.savez(a.save,angles=angles,pred=pred,raw=values,mask=base)
