import numpy as np

# Radius-normalized distance and unit area-mean Lambertian radiance.
u=(np.arange(100000)+.5)/100000
uniform=np.ones_like(u)
center=2*(1-u)
edge=2*u
print("d/R uniform center edge center_error_% edge_error_%")
for d in [.25,.5,1,2,5,10]:
    w=d*d/(d*d+u)**2
    vals=np.array([np.mean(f*w) for f in (uniform,center,edge)])
    exact=1/(1+d*d)
    assert abs(vals[0]-exact)<2e-8
    assert np.allclose(vals[1]+vals[2],2*vals[0],atol=1e-12)
    assert vals[1]>vals[0]>vals[2]
    print(f"{d:.2f}",*(f"{x:.6f}" for x in vals),*(f"{100*(x/vals[0]-1):.3f}" for x in vals[1:]))
assert abs(vals[1]/vals[0]-1)<.004
