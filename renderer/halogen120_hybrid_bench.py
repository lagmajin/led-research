"""Paired GPU tracing benchmarks with distinct interface RNG streams."""
from pathlib import Path
import json,time
import numpy as np
import office_realistic
import mitsuba as mi
import halogen114 as h
import halogen116_fit as fit
import halogen117_trace as source
import halogen119_trace as table
import halogen120_hybridrng as hybrid

mi.set_variant('cuda_ad_spectral');root=Path('renderer/output120-hybrid');root.mkdir(exist_ok=True)
scene,mirror,capsule=table.build_scene(root/'geometry',24,5.,.0065,True,True)
N=100000;events=128;ref,flux=fit.reference();w=np.arange(380.,731.);sp=h.gamma_chart_spectrum(w)
cmf=np.loadtxt(h.ROOT.parent/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')
phot=sp*np.interp(w,cmf[:,0],cmf[:,2]);rho=h.nist_al_reflectance(w);den=np.trapezoid(phot,w)
weights=np.array([np.trapezoid(phot*rho**i,w)/den for i in range(events+1)])
def run(kind,pos,direction,seed):
 start=time.perf_counter()
 if kind=='table':result=table.trace_chunk(scene,mirror,capsule,pos,direction,seed,events);stats=None
 else: result=hybrid.trace_chunk(scene,mirror,capsule,pos,direction,seed,events,True);stats=result[4]
 dirs,depth,_,left=result[:4];elapsed=time.perf_counter()-start;weight=weights[depth];escape=weight.sum()/len(pos)
 theta=np.rad2deg(np.arccos(np.clip(-dirs[:,2],-1,1)));hist=np.histogram(theta,bins=fit.ANGLES,weights=weight)[0]
 model=hist/fit.OMEGA/len(pos)*(flux/escape)
 return {'wall_s':elapsed,'escape':float(escape),'rms':fit.score(model,ref,np.arange(36)),'remaining':left,'fallback':stats}
pos,d=source.sample_rays(10000,12001,5.)
for k in ('table','hybrid'):run(k,pos,d,14001)
records=[]
for i in range(8):
 seed=12051+i;pos,d=source.sample_rays(N,seed,5.);pair={}
 for kind in (('table','hybrid') if i%2==0 else ('hybrid','table')):
  pair[kind]=run(kind,pos,d,seed+10000);print(seed,kind,json.dumps(pair[kind]),flush=True)
 records.append({'seed':seed,**pair})
ratios=np.array([r['hybrid']['wall_s']/r['table']['wall_s'] for r in records]);diff=np.array([r['hybrid']['escape']-r['table']['escape'] for r in records])
assert all(r['hybrid']['fallback']['fallback_rays']>0 for r in records)
assert np.all(np.isfinite(ratios)) and np.all(np.isfinite(diff))
out={'rays':N,'events':events,'runs':records,'median_time_ratio':float(np.median(ratios)),'time_ratios':ratios.tolist(),'mean_paired_escape_difference':float(diff.mean()),'paired_escape_difference_se':float(diff.std(ddof=1)/np.sqrt(len(diff))),'limitations':'Distinct PRNG streams; timings include RNG generation, GPU tracing, readback; exclude scene and initial ray creation.'}
(root/'result.json').write_text(json.dumps(out,indent=2),encoding='utf8');print(json.dumps(out),flush=True)
