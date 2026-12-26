import numpy as np

# Illustrative gas, not a measurement: A [s^-1], k [m^3/s], T [K].
A = 1.0e7
k = 8.0e-19
kb = 1.380649e-23
T = 300.0
source = 1.0e18   # excited particles m^-3 s^-1, held fixed independently of pressure
ps = np.array([0., 0.01, 0.1, 0.5, 1., 2.]) # bar
print('A_s-1=%.3e k_m3_s-1=%.3e T_K=%.1f S_m-3_s-1=%.3e' % (A,k,T,source))
print('p_bar density_m-3 tau_ns radiative_fraction relative_photons fixed_tau_error_percent')
for p in ps:
    density=p*1e5/(kb*T)
    q=k*density
    rate=A+q
    tau=1/rate
    branch=A/rate
    N=source/rate
    photons=A*N
    # tau0 is used without adjusting the source or the radiative coefficient.
    fixed=source
    error=100*(fixed/photons-1)
    # Independent explicit midpoint integration for five lifetimes, calibrated to analytic solution.
    steps=10000
    dt=5*tau/steps
    value=0.
    for _ in range(steps):
        slope=source-rate*value
        value += dt*(source-rate*(value+.5*dt*slope))
    expected=N*(1-np.exp(-5.))
    assert abs(value/expected-1)<2e-8
    assert np.isclose(photons/source,branch,rtol=1e-14)
    print('%.2f %.4e %.4f %.6f %.6f %+.2f' % (p,density,1e9*tau,branch,photons/source,error))
p_half=A*kb*T/k/1e5
print('half_fraction_pressure_bar=%.6f' % p_half)
assert np.isclose(A/(A+k*(p_half*1e5)/(kb*T)),.5)
assert ps[0]==0 and np.isclose(A/(A+k*0),1)
print('assert: passed')


