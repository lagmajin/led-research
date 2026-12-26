import numpy as np

# Illustrative luminance adaptation model, not fitted to human data.
initial=100.; target=.1; tau=60.
def exact(t):
    return target+(initial-target)*np.exp(-t/tau)
def step(a,dt):
    return target+(a-target)*np.exp(-dt/tau)
print("time_s exact_cd_m2")
for t in (0,5,30,60,180):print(f"{t:6d} {exact(t):.9f}")
print("step_s n_updates max_abs_cd_m2 final_cd_m2 final_rel_error")
for dt in (1.,5.,30.,60.):
    a=initial; errors=[]
    for t in np.arange(dt,180.+dt/2,dt):
        a += (target-a)*dt/tau
        errors.append(abs(a-exact(t)))
    rel=(a-exact(180))/exact(180)
    print(f"{dt:6.1f} {len(errors):9d} {max(errors):.9f} {a:.9f} {rel:.9f}")
    assert abs(step(step(initial,dt),dt)-step(initial,2*dt))<1e-12

# A single 90s Euler step overshoots and becomes physically invalid.
euler90=initial+(target-initial)*90/tau
exact90=step(initial,90)
print(f"ninety_second_step euler={euler90:.9f} exact={exact90:.9f}")
assert euler90<0 and exact90>0
# Exact updates at 60 s match 180 one-second exact steps for constant target.
a=initial
for _ in range(3): a=step(a,60.)
b=initial
for _ in range(180): b=step(b,1.)
print(f"exact_60s_x3={a:.9f} exact_1s_x180={b:.9f} abs_difference={abs(a-b):.12f}")
assert abs(a-b)<1e-10 and np.isclose(a,exact(180))
print("assert: passed")
