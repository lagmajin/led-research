"""Order dependence in a hypothetical first-order luminance adaptation model."""
import numpy as np
rng=np.random.default_rng(808080)
tau=2.;dt=1.;alpha=np.exp(-dt/tau);initial=1.;sequences=((1.,100.),(100.,1.));test=10.
def exact(a,lum): return alpha*a+(1-alpha)*lum
def euler(a,lum,n):
 for _ in range(n):a+=(dt/(tau*n))*(lum-a)
 return a
print('sequence mean_luminance final_exact final_100step_euler final_10000step_euler response_test')
vals=[]
for seq in sequences:
 a=initial;b=initial;c=initial
 for lum in seq:a=exact(a,lum);b=euler(b,lum,100);c=euler(c,lum,10000)
 response=test/(test+a);vals.append(a)
 print(f'{seq[0]:.0f}-{seq[1]:.0f}',f'{np.mean(seq):.9f}',f'{a:.9f}',f'{b:.9f}',f'{c:.9f}',f'{response:.9f}')
 assert abs(c-a)<.002
pred=(1-alpha)**2*(sequences[0][1]-sequences[0][0]);assert abs((vals[0]-vals[1])-pred)<1e-12
print('order_difference',f'{vals[0]-vals[1]:.9f}','closed_form',f'{pred:.9f}')
for i in range(10):
 a0=float(rng.uniform(.1,100));x=float(rng.uniform(.1,100));assert abs(exact(exact(a0,x),x)-(np.exp(-2*dt/tau)*a0+(1-np.exp(-2*dt/tau))*x))<1e-12
print('seed 808080 invariant_constant_input passed closed_form_updates 2 euler_100_updates 200')
