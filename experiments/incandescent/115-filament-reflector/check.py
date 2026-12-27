"""Analytic meridional ray and specular reflection in an ideal truncated cone."""
import numpy as np

r0=.006; r1=.021; h=.039; k=(r1-r0)/h; z0=.012
print('theta_deg first_event wall_distance_m outgoing_norm normal_component_before normal_component_after')
for degrees in (0.,20.,40.,60.,75.):
    a=np.deg2rad(degrees); d=np.array([np.sin(a),0.,np.cos(a)])
    denom=d[0]-k*d[2]
    wall=(r0+k*z0)/denom if denom>0 else np.inf
    opening=(h-z0)/d[2]
    if wall<opening:
        pt=np.array([wall*d[0],0.,z0+wall*d[2]])
        normal=np.array([1.,0.,-k]);normal/=np.linalg.norm(normal)
        outgoing=d-2*np.dot(d,normal)*normal
        incoming=np.dot(d,normal); reflected=np.dot(outgoing,normal)
        assert abs(np.linalg.norm(outgoing)-1)<1e-14
        assert abs(incoming+reflected)<1e-14
        assert abs(pt[0]-(r0+k*pt[2]))<1e-14
        print(f'{degrees:.0f} wall {wall:.9f} {np.linalg.norm(outgoing):.9f} {incoming:.9f} {reflected:.9f}')
    else:
        print(f'{degrees:.0f} opening nan 1.000000000 nan nan')
