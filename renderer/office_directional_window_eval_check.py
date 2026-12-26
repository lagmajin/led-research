from pathlib import Path
import sys,tempfile
sys.path.insert(0,str(Path(tempfile.gettempdir())/'mitsuba-rgltest'))
import numpy as np,mitsuba as mi
import office_directional_window as ow
mi.set_variant('cuda_ad_spectral');ow.register(mi)
vals=[]
for theta in (0.,40.,70.):
 r=np.deg2rad(theta); n=np.array([-1.,.01396,0]);n=n/np.linalg.norm(n); direction=n*np.cos(r)+[0,0,np.sin(r)]
 sc={'type':'scene','integrator':{'type':'path'},'sensor':{'type':'perspective','to_world':mi.ScalarTransform4f.look_at(origin=[0,0,0],target=direction.tolist(),up=[0,0,1]),'fov':.01,'film':{'type':'hdrfilm','width':1,'height':1,'pixel_format':'rgb'}},'env':{'type':'office_directional_window','nested_emitter':{'type':'constant','radiance':{'type':'uniform','value':1}}}}
 s=mi.load_dict(sc);ow.prepare_scene(s);a=np.array(mi.render(s,spp=128,seed=61));vals.append(float(a[0,0,1]))
print('camera_background_ys',vals,'ratios',np.array(vals)/vals[0],'expected',ow.transmittance(np.array([0.,40.,70.]))/ow.transmittance(0))
assert np.allclose(np.array(vals)/vals[0],ow.transmittance(np.array([0.,40.,70.]))/ow.transmittance(0),rtol=1e-4)
