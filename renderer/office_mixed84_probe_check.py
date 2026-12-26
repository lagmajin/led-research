"""Compare desk emitter direct estimator with a flat-spectrum rectangle integral."""
import sys,tempfile
sys.path.insert(0,tempfile.gettempdir()+'/mitsuba-rgltest')
import numpy as np,mitsuba as mi
mi.set_variant('cuda_ad_spectral');import office_measured83_probe as p
T=mi.ScalarTransform4f;s=mi.load_dict({'type':'scene','light':{'type':'rectangle','to_world':T.translate([0,0,1])@T.rotate([1,0,0],180),'emitter':{'type':'area','radiance':{'type':'uniform','value':1.}}}})
pts=np.array([[0.,0.,0.]]);v=p.desk_direct(s,pts,524288,123,106.85702725)[0];a=2*np.sqrt(2)*np.arctan(1/np.sqrt(2))*683*106.85702725
print('estimate_lx',v[0],'stderr_lx',v[1],'analytic_lx',a,'zscore',(v[0]-a)/v[1]);assert abs(v[0]-a)<6*v[1]+a*.002
