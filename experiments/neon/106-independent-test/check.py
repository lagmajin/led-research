"""Finite cylindrical-tube line approximation, relative illuminance."""
import numpy as np

L = 1.0               # m
dead = 0.1            # m at each end
N = 400000
z = -L/2+(np.arange(N)+0.5)*L/N

def primitive(t, h):
    return h*h*(t/(2*h*h*(h*h+t*t))+np.arctan(t/h)/(2*h**3))

def integrate(a,b,x,h):
    return primitive(b-x,h)-primitive(a-x,h)

print('x_m h_m uniform shortened same_flux_error_pct same_radiance_loss_pct')
for x in (0.0, .4, .6):
    for h in (.1,.25,.5,1.,2.):
        profile=((np.abs(z)<L/2-dead)).astype(float)
        w=h*h/(h*h+(z-x)**2)**2
        full=integrate(-L/2,L/2,x,h)
        short=integrate(-L/2+dead,L/2-dead,x,h)
        numerical=np.mean(w)*L
        numshort=np.mean(profile*w)*L
        assert np.isclose(full,numerical,rtol=1e-9)
        assert np.isclose(short,numshort,rtol=1e-9)
        print(f'{x:.2f} {h:.2f} {full:.6f} {short:.6f} {(short/(1-2*dead/L)/full-1)*100:+.4f} {(1-short/full)*100:.4f}')
assert abs(integrate(-.4,.4,0,.1)/.8/integrate(-.5,.5,0,.1)-1)>.2
