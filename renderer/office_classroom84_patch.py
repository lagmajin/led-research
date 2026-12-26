"""Render a Lambert patch under the measured classroom illuminance.

The light field here is assumed uniform, not a reconstruction of the classroom.
"""
from pathlib import Path
import sys,tempfile,json
sys.path.insert(0,tempfile.gettempdir()+'/mitsuba-rgltest')
import numpy as np,mitsuba as mi
mi.set_variant('cuda_ad_mono');T=mi.ScalarTransform4f
rho=.76;E=631.;measured_L=149.
s=mi.load_dict({'type':'scene','integrator':{'type':'path','max_depth':4},'sensor':{'type':'perspective','to_world':T.look_at(origin=[0,0,2],target=[0,0,0],up=[0,1,0]),'fov':30,'film':{'type':'hdrfilm','width':32,'height':32,'pixel_format':'luminance'},'sampler':{'type':'independent','sample_count':4096}},'patch':{'type':'rectangle','to_world':T.scale([2,2,1]),'bsdf':{'type':'diffuse','reflectance':rho}},'env':{'type':'constant','radiance':E/np.pi}})
img=np.asarray(mi.render(s,spp=4096,seed=8405));center=float(img[10:22,10:22].mean());expected=E*rho/np.pi
print('rendered_cd_m2',center,'analytic_cd_m2',expected,'photo_measured_cd_m2',measured_L,'analytic_minus_photo_percent',100*(expected/measured_L-1),'render_minus_analytic_percent',100*(center/expected-1))
assert abs(center/expected-1)<.01
out=Path('renderer/output-mixed84-viewer');out.mkdir(exist_ok=True);(out/'classroom_patch.json').write_text(json.dumps({'input_measured_illuminance_lx':E,'paper_reflectance_assumed_lambert':rho,'rendered_luminance_cd_m2':center,'analytic_luminance_cd_m2':expected,'published_hdr_luminance_cd_m2':measured_L,'scope':'uniform-field swatch, not a reconstruction of measured classroom','seed':8405,'spp':4096,'source':'https://doi.org/10.3390/buildings15122131'},indent=2),encoding='utf8')
