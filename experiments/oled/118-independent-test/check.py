"""Two spectral bands with spatially varying mixture on an infinite OLED strip."""
import numpy as np

R=.30; contrast=.8; steps=300000
print('h_over_R x_over_R E_total_W_m2 A_fraction detected_uniform_W_m2 detected_gradient_W_m2 relative_difference_percent quadrature_max_abs')
for h_ratio in (.25,1.,4.):
    h=h_ratio*R
    for x_ratio in (-1.,0.,1.):
        x0=x_ratio*R;t0=-R-x0;t1=R-x0
        integral0=np.pi/2*(t1/np.sqrt(h*h+t1*t1)-t0/np.sqrt(h*h+t0*t0))
        moment=x0*integral0+np.pi/2*h*h*(1/np.sqrt(h*h+t0*t0)-1/np.sqrt(h*h+t1*t1))
        aa=(integral0+contrast*moment/R)/2;bb=integral0-aa
        baseline=.5*integral0;detected=.9*aa+.1*bb
        x=-R+(np.arange(steps)+.5)*(2*R/steps)
        kernel=np.pi*h*h/(2*(h*h+(x-x0)**2)**1.5)
        qa=np.sum(kernel*.5*(1+contrast*x/R))*(2*R/steps)
        qb=np.sum(kernel*.5*(1-contrast*x/R))*(2*R/steps)
        error=max(abs(qa-aa),abs(qb-bb))
        print(f'{h_ratio:.2f} {x_ratio:+.1f} {integral0:.9f} {aa/integral0:.9f} {baseline:.9f} {detected:.9f} {(detected/baseline-1)*100:+.9f} {error:.3e}')
        assert error<1e-9
        assert abs(aa+bb-integral0)<1e-14
        if x_ratio==0:assert abs(aa/integral0-.5)<1e-14
        if x_ratio!=0:assert abs(detected/baseline-1)>.005
assert abs(1.+contrast*(-1))>0
