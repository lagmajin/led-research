"""Fixed-seed linear light/path decomposition with signed Monte Carlo residuals."""
import numpy as np

rng = np.random.default_rng(112)
truth = np.array([[2., .2, .1], [.3, 1.1, .4], [.1, .3, .5]])
# Each row is a source and each column an exclusive path class.
print('truth source sums:', truth.sum(axis=1))
print('truth path sums:', truth.sum(axis=0))
print('truth total:', truth.sum())
assert np.allclose(truth.sum(axis=1).sum(), truth.sum(axis=0).sum())
paths = rng.exponential(truth, size=(4096, 3, 3))
depth1 = paths[:, :, 0]
depth2 = paths[:, :, :2].sum(axis=2)
depth16 = paths.sum(axis=2)
parts = np.stack((depth1, depth2-depth1, depth16-depth2), axis=2)
err = np.max(np.abs(parts.sum(axis=(1, 2)) - paths.sum(axis=(1, 2))))
print('same sample closure max abs:', err)
assert err < 1e-12
# Separately estimated depths have no samplewise nesting, even for positive truth.
independent1 = rng.exponential(2., 4096)
independent2 = rng.exponential(2.2, 4096)
diff = independent2 - independent1
print('independent difference mean:', diff.mean())
print('independent difference negative fraction:', (diff < 0).mean())
assert (diff < 0).any()
assert abs(diff.mean() - .2) < .15
