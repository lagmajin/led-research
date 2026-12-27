"""Centered point source, concentric curved shell, and a black angular cap."""
import numpy as np
N=1000000;n=1.46;R=((n-1)/(n+1))**2;A=2*R/(1+R);T=(1-R)/(1+R);cap=.95;p=(1-cap)/2
print('n interface_R slab_T slab_R reversed_exit_probability')
print(f'{n:.2f} {R:.9f} {T:.9f} {A:.9f} {A/(1+A):.9f}')
print('cap_single_pass_escape cap_with_reflections_escape difference')
print(f'{1-p:.9f} {1-p*(1+A):.9f} {-p*A:.9f}')
print('case expected_escape mc_escape expected_reverse mc_reverse remaining')
for name,occluder in [('open',False),('cap',True)]:
 rng=np.random.default_rng(122);mu=2*rng.random(N)-1;sign=np.ones(N,dtype=np.int8)
 # 0: cavity outward, 1: glass outward, 2: glass inward, 3: escaped, 4: blocked.
 state=np.zeros(N,dtype=np.uint8)
 for _ in range(64):
  cavity=state==0;outward=state==1;inward=state==2;z=rng.random(N)
  blocked=cavity & (sign*mu>cap) if occluder else np.zeros(N,dtype=bool)
  alive=cavity&~blocked;reflect=alive&(z<R);enter=alive&~reflect
  state[blocked]=4;sign[reflect]*=-1;state[enter]=1
  leave=outward&(z>=R);state[leave]=3;state[outward&~leave]=2
  into_cavity=inward&(z>=R);sign[into_cavity]*=-1;state[into_cavity]=0;state[inward&~into_cavity]=1
 remaining=int(np.count_nonzero(state<3));escaped=state==3;esc=float(escaped.mean())
 # For cap case the reversed outgoing fraction is not reported analytically.
 reversed_fraction=float(np.mean((sign<0)&escaped));expected=1-p*(1+A) if occluder else 1.
 exp_rev=float('nan') if occluder else A/(1+A)
 print(f'{name} {expected:.9f} {esc:.9f} {exp_rev:.9f} {reversed_fraction:.9f} {remaining}')
 assert remaining==0 and abs(esc-expected)<.001
 if not occluder:assert abs(reversed_fraction-exp_rev)<.001
