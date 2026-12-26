"""Independently validate all 196 direct terms against LDT audit function."""
from pathlib import Path
import numpy as np
import office_cie171_photo_audit as audit
root=Path(__file__).resolve().parent
z=np.load(root/'output-cie171-49-measured-1m/comparison.npz');points=z['points'];w,h=6.78,6.72
lamps=np.array([[w*.25,h*.25,3.14],[w*.25,h*.75,3.14],[w*.75,h*.25,3.14],[w*.75,h*.75,3.14]])
out=points[:,None,:]-lamps[None,:,:];r=np.linalg.norm(out,axis=2);direct=[]
for i in range(4):
 _,_,v,lm,factor,_,_=audit.read_luminaire(i+1);q=out[:,i,:];gamma=np.rad2deg(np.arccos(np.clip(-q[:,2]/r[:,i],-1,1)));C=np.mod(np.rad2deg(np.arctan2(-q[:,0],q[:,1])),360)
 direct.append(audit.intensity(v,lm,gamma,C,factor)*(-q[:,2])/r[:,i]**3)
independent=np.sum(direct,axis=0);delta=independent-z['direct'];print('points',len(points),'light_terms',len(points)*4,'direct_lx_max_abs_error',np.max(np.abs(delta)))
assert np.max(np.abs(delta))<1e-10
print('independent NumPy audit and renderer direct estimates agree; does not test indirect or real-world geometry')
