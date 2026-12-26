import numpy as np

# Hypothetical rectilinear retinal displacement and box temporal integration.
speed_deg_s=5.0
window_s=0.020
distance=speed_deg_s*window_s
freq=np.array([0.,5.,10.,20.,40.])
def amplitude(freq,steps):
    t=((np.arange(steps)+.5)/steps-.5)*distance
    return np.mean(np.cos(2*np.pi*freq[:,None]*t[None,:]),axis=1)

exact=np.sinc(freq*distance)
ref=amplitude(freq,65536)
assert np.max(np.abs(exact-ref))<1e-8
print(f"velocity_deg_s={speed_deg_s:.6f} integration_s={window_s:.6f} travel_deg={distance:.6f}")
print("cycles_per_degree analytic midpoint_4 midpoint_8 midpoint_16 midpoint_64")
values=[amplitude(freq,n) for n in (4,8,16,64)]
for i,f in enumerate(freq):
 print(f"{f:17.3f} {exact[i]:.9f} "+" ".join(f"{v[i]:.9f}" for v in values))
assert abs(values[0][-1])>.999999 and abs(exact[-1])<1e-12
# Independent fixed-seed Monte Carlo tests the signed response, not the modulus.
rng=np.random.default_rng(66066);N=200000;f=5.;z=(rng.random(N)-.5)*distance;v=np.cos(2*np.pi*f*z);mean=v.mean();se=v.std(ddof=1)/np.sqrt(N);truth=np.sinc(f*distance)
assert abs(mean-truth)<5*se
print(f"mc_freq={f:.1f} samples={N} signed_mean={mean:.9f} analytic={truth:.9f} stderr={se:.9f}")
print("assert: passed")
