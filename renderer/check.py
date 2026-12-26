import numpy as np
from eye import apply_glare, blur

point=np.zeros((201,201,3));point[100,100]=1
unchanged=apply_glare(point,0)
scattered=apply_glare(point,.18)
assert np.array_equal(unchanged,point)
assert np.allclose(scattered.sum(axis=(0,1)),1,rtol=1e-12,atol=1e-12)
assert 0<scattered[100,110,0] and scattered[100,100,0]<1
edge=np.zeros_like(point);edge[0,0]=1
assert 0<blur(edge,14).sum()<3
print('zero scatter: identity; central impulse sums:',scattered.sum(axis=(0,1)))
print('edge impulse sum:',blur(edge,14).sum(),'assert: passed')
