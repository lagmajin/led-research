"""Check Mitsuba thin dielectric's normal-incidence sampling against Fresnel."""
import numpy as np
import office_realistic
import mitsuba as mi
mi.set_variant('scalar_rgb');b=mi.load_dict({'type':'thindielectric','int_ior':1.52,'ext_ior':1.0});si=mi.SurfaceInteraction3f();si.wi=mi.Vector3f(0,0,1);r=((1.52-1)/(1.52+1))**2;expected=2*r/(1+r)
s,w=b.sample(mi.BSDFContext(),si,0.,[.5,.5]);print('thin_glass_expected_R',f'{expected:.12f}','mitsuba_probability',f'{s.pdf:.12f}','difference',f'{abs(s.pdf-expected):.12e}');assert s.wo.z>0 and abs(s.pdf-expected)<1e-6
s,w=b.sample(mi.BSDFContext(),si,.5,[.5,.5]);assert s.wo.z<0 and abs(s.pdf-(1-expected))<1e-6
print('assert: passed; ideal incoherent thin slab only')
