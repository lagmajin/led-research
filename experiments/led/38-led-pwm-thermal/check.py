import numpy as np

# First-order junction thermal model, temperatures in K relative to ambient.
R, C, power, duty = 10.0, 0.01, 2.0, 0.3
tau = R * C
print('Rth=%.1f K/W Cth=%.3f J/K tau=%.3f s P_on=%.1f W duty=%.1f' % (R,C,tau,power,duty))
print('frequency_Hz  Tmin_K  Tmax_K  mean_K  ripple_K  peak_error_percent')
for f in [0.5, 2, 10, 100, 1000]:
    period = 1/f
    a = np.exp(-duty*period/tau)
    b = np.exp(-(1-duty)*period/tau)
    high = R*power*(1-a)/(1-a*b)
    low = b*high
    # Independent time-domain midpoint quadrature of the exact phase trajectories.
    n=200000
    t=(np.arange(n)+0.5)*period/n
    samples=np.where(t<duty*period, R*power+(low-R*power)*np.exp(-t/tau), high*np.exp(-(t-duty*period)/tau))
    mean=samples.mean()
    assert abs(mean-R*power*duty)<1e-7
    assert abs(samples.min()-low)<0.002 and abs(samples.max()-high)<0.002
    print('%12.1f %7.4f %7.4f %7.4f %9.4f %19.2f' % (f,low,high,mean,high-low,100*(high-mean)/high))
print('average_power_W=%.3f average_temperature_rise_K=%.3f' % (power*duty,R*power*duty))
