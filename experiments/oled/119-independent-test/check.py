"""Tilted Lambert OLED disk illuminating an axial horizontal point."""
import numpy as np

R=.15;L=1.

def integrate(h,tilt,nr=600,nphi=1024):
    r=(np.arange(nr)+.5)*R/nr
    phi=(np.arange(nphi)+.5)*2*np.pi/nphi
    u=r[:,None]*np.cos(phi)[None,:]
    z=h+u*np.sin(tilt)
    distance2=h*h+r[:,None]**2+2*h*u*np.sin(tilt)
    return float(np.sum(L*h*np.cos(tilt)*z/distance2**2*r[:,None])*(R/nr)*(2*np.pi/nphi))

print('h_over_R tilt_deg numerical_lx far_field_lx far_field_error_percent quadrature_diff_lx')
for ratio in (1.,2.,5.,10.):
    for deg in (0.,30.,60.):
        h=ratio*R;angle=np.deg2rad(deg)
        ref=integrate(h,angle);coarse=integrate(h,angle,300,512)
        distant=L*np.pi*R*R*np.cos(angle)/(h*h)
        print(f'{ratio:4.1f} {deg:4.0f} {ref:.9f} {distant:.9f} {(distant/ref-1)*100:+.9f} {abs(ref-coarse):.3e}')
        assert abs(ref-coarse)<1e-5
        if deg==0:
            exact=np.pi*L*R*R/(h*h+R*R)
            assert abs(ref-exact)<2e-6
