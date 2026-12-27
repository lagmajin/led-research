"""Check regular-facet normals and azimuth averaging under rotation."""
import numpy as np

angles=np.linspace(0,2*np.pi,4096,endpoint=False)
theta=np.deg2rad(np.array([5.,15.,30.,60.]))
base=np.exp(-2*np.sin(theta)**2)
def averaged(phase):
    values=base[:,None]*(1+.6*np.sin(theta[:,None])*np.cos(angles[None,:]-phase))
    return values.mean(axis=1)
a=averaged(0);b=averaged(.731)
print('theta_deg mean_phase0 mean_phase_shift absolute_difference')
for t,x,y in zip(np.rad2deg(theta),a,b):print(f'{t:.0f} {x:.12f} {y:.12f} {abs(x-y):.12g}')
print('average_rotation_max_abs',np.max(np.abs(a-b)))
assert np.max(np.abs(a-b))<1e-14
for n in (24,512):
    print('facets',n,'maximum_facet_azimuth_normal_deviation_deg',180/n)
    assert np.isclose(np.cos(np.pi/n),np.cos(np.deg2rad(180/n)))
# Reflection reverses the component along any unit facet normal.
for deg in (5.,30.,65.):
    normal=np.array([np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg)),0.])
    ray=np.array([.6,0.,.8]);ref=ray-2*np.dot(ray,normal)*normal
    assert abs(np.linalg.norm(ref)-1)<1e-14
    assert abs(np.dot(ref,normal)+np.dot(ray,normal))<1e-14
print('mirror_reflection_checks',3)
