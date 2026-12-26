"""Compare an assumed Lambert panel with independent published lux readings.

Mokran et al. (2026), Tables 5–7, CC BY 4.0, DOI 10.1080/15502724.2025.2577328.
IES digital data were not available; I0 derives from the paper's point estimate.
"""
from pathlib import Path
import sys,tempfile,json,csv
sys.path.insert(0,tempfile.gettempdir()+'/mitsuba-rgltest')
import numpy as np,mitsuba as mi,drjit as dr
mi.set_variant('cuda_ad_mono');T=mi.ScalarTransform4f
h=np.array([1,1.5,2,3,4,5,6,7.]);offset=np.array([0,.5,1.]);measured=np.array([[1447.2,646.4,384.,177.,101.,65.,45.,33.],[1041.7,538.7,343.3,166.8,97.1,67.5,47.,34.],[451.3,360.4,262.1,146.2,92.3,63.7,44.,33.]])
I0=1689.4;area=.55**2;L=I0/area
s=mi.load_dict({'type':'scene','panel':{'type':'rectangle','to_world':T.rotate([1,0,0],180)@T.scale([.275,.275,1]),'emitter':{'type':'area','radiance':float(L)}}});em=s.emitters()[0]
seed=8555;samples=262144;vals=[];errs=[];numerical=[];point=[]
q=(np.arange(1024)+.5)/1024*.55-.275;x,y=np.meshgrid(q,q)
for off in offset:
 for z in h:
  # Sensor is below source looking up; x offset in its receiving plane.
  rng=np.random.default_rng(seed);uv=rng.random((samples,2),dtype=np.float32);it=dr.zeros(mi.Interaction3f,samples);it.p=mi.Point3f(float(off),0.,float(-z));ds,weight=em.sample_direction(it,mi.Point2f(mi.Float(uv[:,0]),mi.Float(uv[:,1])),True);v=np.asarray(weight*dr.maximum(ds.d.z,0.),dtype=float);vals.append(v.mean());errs.append(v.std(ddof=1)/np.sqrt(samples));d2=(x-off)**2+y*y+z*z;numerical.append(float(L*area*np.mean(z*z/(d2*d2))));point.append(float(I0*z*z/(off*off+z*z)**2));seed+=1
v=np.array(vals).reshape(3,8);sigma=np.array(errs).reshape(3,8);quad=np.array(numerical).reshape(3,8);pt=np.array(point).reshape(3,8)
assert np.all(np.abs(v-quad)<5*sigma+quad*2e-4)
def stats(a):
 d=a-measured;return {'rmse_lx':float(np.sqrt(np.mean(d*d))),'mae_lx':float(np.mean(np.abs(d))),'mape_percent':float(np.mean(np.abs(d)/measured)*100),'bias_lx':float(d.mean()),'max_abs_lx':float(np.max(np.abs(d)))}
print('panel_samples_per_point',samples,'seed_base',8555,'calibrated_I0_cd',I0,'nadir_input_source derived from rounded published point calculation')
print('area_MC_vs_quadrature_max_abs_lx',np.max(abs(v-quad)),'max_mc_stderr_lx',sigma.max())
flux_I0=4925/np.pi;flux_v=v*(flux_I0/I0);print('flux_normalized_assumed_Lambert_I0_cd',flux_I0,'area_vs_measured',stats(flux_v));print('assumed_Lambert_area_vs_measured',stats(v));print('assumed_Lambert_point_vs_measured',stats(pt));print('center_1m measured',measured[0,0],'area',v[0,0],'point',pt[0,0]);print('offaxis1m_height1m measured',measured[2,0],'area',v[2,0],'point',pt[2,0])
out=Path(__file__).parent/'output-mixed85-viewer';out.mkdir(exist_ok=True)
with (out/'panel_validation_24.csv').open('w',newline='',encoding='utf8') as f:
 c=csv.writer(f);c.writerow(['offset_m','height_m','published_lx','lambert_area_lx','mc_stderr_lx','lambert_point_lx','midpoint_quad_lx','flux_normalized_area_lx'])
 for i,o in enumerate(offset):
  for j,z in enumerate(h):c.writerow([o,z,measured[i,j],v[i,j],sigma[i,j],pt[i,j],quad[i,j],flux_v[i,j]])
(out/'panel_validation_summary.json').write_text(json.dumps({'source':'https://doi.org/10.1080/15502724.2025.2577328','published_measurement_points':24,'IES_table_available':False,'assumptions':'uniform Lambert face, I0=1689.4 cd derived from rounded paper point prediction, no room reflections','samples_per_point':samples,'flux_normalized_nadir_cd':float(flux_I0),'flux_normalized_area':stats(flux_v),'area':stats(v),'point':stats(pt),'max_mc_stderr_lx':float(sigma.max())},indent=2),encoding='utf8')
