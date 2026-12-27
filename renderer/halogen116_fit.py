"""Fit one assumed cone opening using even angular bins; validate odd bins.

The measured 0–90° total flux is used to normalize each candidate. The cone
and gray reflectance are hypotheses, not measured properties of the lamp.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import halogen114
import halogen115_trace as trace

OUT=Path(__file__).resolve().parent/'output116-fit'
ANGLES=np.linspace(0,90,37)
OMEGA=2*np.pi*(np.cos(np.deg2rad(ANGLES[:-1]))-np.cos(np.deg2rad(ANGLES[1:])))


def reference():
    a,v,_,_=halogen114.measured_inputs(); x=np.linspace(0,90,90001)
    weighted=2*np.pi*np.interp(x,a,v)*.138*np.sin(np.deg2rad(x))
    flux=np.array([np.trapezoid(weighted[(x>=lo)&(x<=hi)],np.deg2rad(x[(x>=lo)&(x<=hi)])) for lo,hi in zip(ANGLES[:-1],ANGLES[1:])])
    return flux/OMEGA,float(flux.sum())


def estimate(radius,reflectance,count,seeds):
    trace.R0=radius;trace.K=(trace.R1-radius)/trace.H
    if reflectance=='nist-al':
        wave=np.arange(380.,731.);s=halogen114.gamma_chart_spectrum(wave)
        cmf=np.loadtxt(halogen114.ROOT.parent/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')
        phot=s*np.interp(wave,cmf[:,0],cmf[:,2]);refl=halogen114.nist_al_reflectance(wave);den=np.trapezoid(phot,wave)
        bounce_weights=np.array([np.trapezoid(phot*refl**n,wave)/den for n in range(33)])
    else:
        bounce_weights=float(reflectance)**np.arange(33)
    curves=[]; escape=[]; total_time=[]
    for seed in seeds:
        r,d,b,f,u,_=trace.simulate(count,seed,cull=True)
        theta=np.rad2deg(np.arccos(np.clip(r[:,2],-1,1)));weight=bounce_weights[d]
        hist=np.histogram(theta,bins=ANGLES,weights=weight)[0]
        curves.append(hist/OMEGA/count);escape.append(weight.sum()/count)
    return np.array(curves),np.array(escape)


def score(model,ref,indices):
    return float(np.sqrt(np.sum(OMEGA[indices]*(model[indices]-ref[indices])**2)/np.sum(OMEGA[indices]*ref[indices]**2)))


def main():
    p=argparse.ArgumentParser();p.add_argument('--train-rays',type=int,default=100000);p.add_argument('--test-rays',type=int,default=500000);a=p.parse_args()
    OUT.mkdir(exist_ok=True);ref,flux=reference();even=np.arange(0,36,2);odd=np.arange(1,36,2);candidates=[]
    for r in np.arange(.0035,.01001,.0005):
        curves,escape=estimate(r,'nist-al',a.train_rays,(11601,11602));model=curves.mean(axis=0)*(flux/escape.mean())
        item={'radius_m':round(float(r),7),'reflectance':'nist-al','train_rmse':score(model,ref,even)};candidates.append(item)
        print('train radius_mm',r*1000,'even_rmse',item['train_rmse'],flush=True)
    best=min(candidates,key=lambda x:x['train_rmse']); results=[]
    for name,r,rho in [('previous',.006,1.),('material_only',.006,'nist-al'),('selected',best['radius_m'],'nist-al')]:
        curves,escape=estimate(r,rho,a.test_rays,(11651,11652,11653,11654)); model=curves.mean(axis=0)*(flux/escape.mean()); per_seed=curves*(flux/escape[:,None]);err=per_seed.std(axis=0,ddof=1)/2
        item={'name':name,'radius_m':r,'reflectance':rho,'weighted_escape':float(escape.mean()),'source_lm':float(flux/escape.mean()),'full_rmse':score(model,ref,np.arange(36)),'holdout_odd_rmse':score(model,ref,odd)};results.append(item)
        np.savetxt(OUT/f'{name}.csv',np.column_stack(((ANGLES[:-1]+ANGLES[1:])/2,model,ref,err)),delimiter=',',header='theta_deg,model_cd,measured_cd,seed_stderr_cd',comments='')
        print('validation',json.dumps(item),flush=True)
    (OUT/'result.json').write_text(json.dumps({'training_seed':[11601,11602],'test_seed':[11651,11652,11653,11654],'train_rays':a.train_rays,'test_rays':a.test_rays,'best':best,'candidates':candidates,'results':results},indent=2))


if __name__=='__main__': main()
