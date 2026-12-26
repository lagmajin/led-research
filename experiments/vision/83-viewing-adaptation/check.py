import numpy as np

# Hypothetical linear leaky state, not a fitted human-vision model.
tau, horizon, flash, amp, background = 0.1, 1.0, 0.002, 100.0, 1.0
nframes, nphase = 60, 10000
frame = horizon / nframes
rng = np.random.default_rng(838383)
def exact(start):
    end = start + flash
    return background * (1 - np.exp(-horizon / tau)) + amp * (np.exp(-(horizon-end)/tau) - np.exp(-(horizon-start)/tau))
def midpoint(start):
    t = (np.arange(nframes) + 0.5) * frame
    q = np.exp(-frame/tau)
    a = 0.0
    for x in t:
        a = a*q + (1-q)*(background + amp*(start <= x < start+flash))
    return a
base = horizon - 2*frame
phases = (np.arange(nphase)+0.5)/nphase * frame
starts = base + phases
truth = np.array([exact(s) for s in starts])
naive = np.array([midpoint(s) for s in starts])
error = naive-truth
for label, idx in [('miss', 0), ('hit', np.argmin(np.abs(phases-(frame/2-flash/2))))]:
    print(f'{label} phase_ms {phases[idx]*1000:.6f} exact {truth[idx]:.9f} midpoint {naive[idx]:.9f} error {error[idx]:.9f}')
print(f'phase_count {nphase} hit_count {np.count_nonzero(naive > 1.01)}')
print(f'exact_mean {truth.mean():.9f} midpoint_mean {naive.mean():.9f} rmse {np.sqrt(np.mean(error**2)):.9f} max_abs {np.max(np.abs(error)):.9f}')
print(f'exact_updates_per_flash 3 midpoint_updates_per_flash {nframes} seed 838383')
# Exact split at the flash boundaries versus formula for random start times.
def split(s):
    q = lambda d: np.exp(-d/tau)
    a = background*(1-q(s))
    a = a*q(flash)+(background+amp)*(1-q(flash))
    a = a*q(horizon-s-flash)+background*(1-q(horizon-s-flash))
    return a
assert max(abs(split(s)-exact(s)) for s in rng.uniform(0, horizon-flash, 100)) < 1e-12
assert np.count_nonzero(naive > 1.01) == 1200
assert np.sqrt(np.mean(error**2)) > 3
print('checks passed')
