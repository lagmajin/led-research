"""US DOE I-35W Appendix B.2/B.3 lane means, in lx."""
import numpy as np

rng = np.random.default_rng(92)
rows = {
    'S': [[16.23,13.40,11.17,8.91,6.63], [14.66,12.35,10.15,8.44,6.11],
          [16.18,13.95,11.42,9.61,6.97], [16.28,13.01,10.54,8.24,6.10],
          [16.61,13.14,10.11,8.32,5.99], [16.34,13.44,10.31,7.87,5.41],
          [15.53,12.18,9.11,6.84,4.77]],
    'N': [[18.28,14.37,10.03,8.12,5.77], [16.17,12.68,9.51,7.19,5.10],
          [18.19,15.09,11.05,8.10,6.23], [16.43,13.10,10.00,7.37,5.38],
          [16.53,13.03,9.57,7.41,5.41], [16.87,13.10,9.97,7.18,4.78],
          [15.80,12.81,8.94,6.13,4.25]]
}


hours = np.array([3590, 4680, 7266, 9432, 12034, 13320])
observations = np.asarray(list(rows.values()))
gain = observations[:, 1:] / observations[:, :1]
target = gain[:, :, [1, 3]]
ends = (gain[:, :, [0, 4]] * 3 + gain[:, :, [4, 0]]) / 4
piece = (gain[:, :, [0, 4]] + gain[:, :, 2:3]) / 2
r = (ends - target) / target
d = (piece - ends) / target
assert np.allclose(d * target, (gain[:, :, 2:3] - gain[:, :, [0, 4]].mean(2, keepdims=True)) / 2)


def weight(r, d):
    denom = np.sum(d*d)
    return float(np.clip(-np.sum(r*d) / denom, 0, 1)) if denom else 0.


def mse(r, d, w):
    return np.mean((r+w*d)**2)


assert weight(np.ones(3), np.zeros(3)) == 0
for _ in range(128):
    e, slope = rng.normal(size=(2, 8))
    opt = weight(e, slope)
    grid = np.linspace(0, 1, 101)
    assert mse(e, slope, opt) <= np.min(np.mean((e + grid[:, None]*slope)**2, axis=1)) + 1e-14

print("hours weight train_rms_ends train_rms_fit test_rms_ends test_rms_fit")
predictions = []
A = B = 0.
uses = 0
for t in range(1, len(hours)):
    tr, td = r[:, :t], d[:, :t]
    A += np.sum(r[:, t-1]*d[:, t-1])
    B += np.sum(d[:, t-1]**2)
    w = float(np.clip(-A/B,0,1)) if B else 0.
    uses += int(w > 0.)
    assert abs(w-weight(tr, td)) < 1e-14
    assert mse(tr, td, w) <= min(mse(tr, td, 0), mse(tr, td, 1)) + 1e-14
    predictions.append(r[:, t] + w*d[:, t])
    print(hours[t], f"{w:.6f}", *(f"{100*np.sqrt(mse(e,z,v)):.5f}"
                                for e,z in [(tr,td), (r[:, t], d[:, t])] for v in (0,w)))

errors = np.stack([r[:,1:], (r+d)[:,1:], np.stack(predictions, axis=1)]) * 100
assert errors.shape == (3,2,5,2)
print("method rms_pct median_abs_pct p95_abs_pct max_abs_pct worse_than_ends")
for name, e in zip(["ends", "piece", "forward"], errors):
    print(name, f"{np.sqrt(np.mean(e**2)):.5f}",
          *(f"{p:.5f}" for p in np.percentile(abs(e), [50,95,100])),
          np.count_nonzero(abs(e) > abs(errors[0])+1e-10))
print("train_pairs_full train_pairs_incremental folds_using_center")
print(4*sum(range(1,6)), 4*5, uses)
assert uses == 1
assert np.mean(errors[2]**2) < np.mean(errors[0]**2)
assert np.median(abs(errors[2])) > np.median(abs(errors[0]))
assert np.count_nonzero(abs(errors[2]) > abs(errors[0])+1e-10) == 2
