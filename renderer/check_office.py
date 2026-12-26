"""NumPy-only reference input and pairwise image consistency checks."""
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parent
root=p/'local-data/task70'
names=['ceiling','chairs','couch','cupboard','desk_legs','desk','door','floor','walls','monitors','frame']
for name in names:
 a=np.loadtxt(root/('T70_office_'+name+'.csv'),delimiter=',',skiprows=1)
 assert a.shape==(36,2) and np.all(np.diff(a[:,0])>0) and np.all((a[:,1]>=0)&(a[:,1]<=1))
 print('reflectance',name,'range_nm',int(a[0,0]),int(a[-1,0]),'range',round(a[:,1].min(),5),round(a[:,1].max(),5))
a=np.loadtxt(root/'Fluorescent_840.csv',delimiter=',',skiprows=1)
assert a.shape==(81,2) and np.all(np.diff(a[:,0])==5) and np.all(a[:,1]>=0)
print('source',len(a),'points',int(a[0,0]),int(a[-1,0]),'peak_nm',a[np.argmax(a[:,1]),0])
# Common measured range 380--730 nm. Color is an independent quadrature check.
cmf=np.loadtxt(p.parent/'experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')
a=a[a[:,0]<=730]
xyz=np.array([np.trapezoid(a[:,1]*np.interp(a[:,0],cmf[:,0],cmf[:,i]),a[:,0]) for i in (1,2,3)])
source_rgb=np.array([[3.2406,-1.5372,-.4986],[-.9689,1.8758,.0415],[.0557,-.204,1.057]])@xyz
source_rgb/=max(source_rgb)
print('source_xyz_chromaticity', xyz[:2]/sum(xyz), 'source_linear_srgb_max_normalized',source_rgb)
# Eulumdat is present but not used in this render. Show why this matters.
lines=(root/'2722-001_98W.ldt').read_text().splitlines()
assert [int(lines[i]) for i in (3,5)]==[4,181] and int(lines[2])==4
v=np.array([float(x) for x in lines[227:]]).reshape(2,181)
for deg in (0,30,45,60,75):
 print('ldt_gamma_deg',deg,'C0_over_I0',v[0,2*deg]/v[0,0],'C90_over_I0',v[1,2*deg]/v[1,0],'lambert_over_I0',np.cos(np.deg2rad(deg)))
files=[p/'output-task70-office/room_linear.npy',p/'output-task70-office-seed43/room_linear.npy']
if all(x.exists() for x in files):
 x,y=[np.load(f).astype('float64') for f in files]
 assert x.shape==y.shape==(1080,1920,3) and np.all(np.isfinite(x)) and np.all(np.isfinite(y))
 k=np.array([.2126,.7152,.0722]); l1=x@k;l2=y@k;avg=(l1+l2)/2;delta=l1-l2
 mask=avg>1e-4
 print('paired seeds 42,43 spp 2048 each, linear RGB luminance')
 print('mean',avg.mean(),'masked_pixels',mask.sum(),'rmse',np.sqrt(np.mean(delta[mask]**2)),'rmse_over_mean_masked',np.sqrt(np.mean(delta[mask]**2))/avg[mask].mean())
 print('abs_difference_percentiles_masked',np.percentile(np.abs(delta[mask]),[50,95,99]),'max',np.max(np.abs(delta[mask])))
print('assert: passed')
