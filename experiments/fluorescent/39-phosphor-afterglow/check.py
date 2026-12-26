import numpy as np

# Model: emitted converted power follows incident absorbed UV power through
# a linear single-exponential decay; eta is radiometric conversion efficiency.
P = 1.0       # W absorbed UV during pulse
eta = 0.6     # emitted visible W / absorbed UV W at constant input
d = 0.25
tau = 0.01    # s
n = 200000
print('P_on_W=%.2f eta=%.2f duty=%.2f tau_s=%.3f' % (P, eta, d, tau))
print('| f_Hz | min_W | max_W | mean_W | pp_over_mean | instantaneous_RMSE_W | numerical_mean_W |')
print('|---:|---:|---:|---:|---:|---:|---:|')
for f in [1., 10., 100., 1000.]:
    T = 1/f
    a = np.exp(-d*T/tau)
    b = np.exp(-(1-d)*T/tau)
    hi = eta*P*(1-a)/(1-a*b)
    lo = b*hi
    t=(np.arange(n)+0.5)*T/n
    power=np.where(t<d*T, eta*P+(lo-eta*P)*np.exp(-t/tau), hi*np.exp(-(t-d*T)/tau))
    ideal=np.where(t<d*T, eta*P, 0.)
    avg=power.mean()
    rmse=np.sqrt(np.mean((power-ideal)**2))
    # Independent implicit midpoint ODE integration, initialized at exact cycle endpoint.
    # n divisible by 4: transition aligns exactly with a step boundary.
    dt=T/n
    k=dt/(2*tau)
    state=lo
    total=0.
    for i in range(n):
        u=eta*P if i<n//4 else 0.
        nxt=((1-k)*state+2*k*u)/(1+k)
        total+=(state+nxt)*0.5
        state=nxt
    numerical=total/n
    assert abs(state-lo)<2e-7
    assert abs(avg-eta*P*d)<1e-8
    assert abs(numerical-avg)<1e-7
    assert lo <= avg <= hi
    print('| %.0f | %.6f | %.6f | %.6f | %.6f | %.6f | %.6f |' % (f,lo,hi,avg,(hi-lo)/avg,rmse,numerical))
