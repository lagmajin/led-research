"""GPU point-light axis test against a Lambert patch's analytic response."""
import numpy as np
import office_realistic
import mitsuba as mi

mi.set_variant('cuda_ad_spectral')
w=np.arange(380.,731.)
cmf=np.loadtxt('experiments/simulation/57-cie-multibounce/CIE_xyz_1931_2deg.csv',delimiter=',')
v=np.interp(w,cmf[:,0],cmf[:,2]); values=np.ones(len(w)); values/=np.trapezoid(values*v,w)
values*=312.26364/683/float(mi.MI_CIE_Y_NORMALIZATION)
spec={'type':'regular','wavelength_min':380.,'wavelength_max':730.,'values':', '.join(str(float(x)) for x in values)}
s=mi.load_dict({'type':'scene','integrator':{'type':'path','max_depth':2},
 'sensor':{'type':'perspective','fov':.01,'to_world':mi.ScalarTransform4f.look_at(origin=[0,0,2],target=[0,0,0],up=[0,1,0]),'film':{'type':'hdrfilm','width':1,'height':1,'pixel_format':'rgb','rfilter':{'type':'box'}},'sampler':{'type':'independent','sample_count':65536}},
 'plane':{'type':'rectangle','bsdf':{'type':'diffuse','reflectance':{'type':'uniform','value':1}}},
 'spot':{'type':'spot','to_world':mi.ScalarTransform4f.look_at(origin=[0,0,1],target=[0,0,0],up=[0,1,0]),'cutoff_angle':76,'beam_width':75,'intensity':spec,'texture':{'type':'bitmap','filename':'renderer/output114-final/distribution.exr','raw':True}}})
rgb=np.asarray(mi.render(s,seed=1,spp=65536))[0,0]
actual=float(rgb@np.array([.212671,.715160,.072169]))
expected=312.26364/(683*np.pi)
print('rendered_Y',actual,'analytic_Y',expected,'relative_error',actual/expected-1)
assert abs(actual/expected-1)<.01
