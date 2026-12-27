import numpy as np


def track(s, peaks):
    # No predicted astronomical positions in the association cost.
    result = np.empty((len(s), 2))
    for day in np.unique(s[:, 1]):
        ids = np.where(s[:, 1] == day)[0]
        ids = ids[np.argsort(s[ids, 2])]
        choices = []
        links = []
        for k, i in enumerate(ids):
            v = peaks[(peaks[:, 0] == s[i, 0]) & (peaks[:, 1] <= 0.8)]
            xy = v[:, 2:4]
            cost = -np.log(v[:, 4] / v[:, 4].max()) + 1.5 * (v[:, 1] == 0.6)
            if k:
                step = round(10 * (s[i, 2] - s[ids[k - 1], 2]))
                dist = np.linalg.norm(xy[:, None] - choices[-1], axis=2)
                trans = prev + np.maximum(dist - 10 * step, 0) ** 2 / 64
                links.append(trans.argmin(1))
                cost += trans.min(1)
            choices.append(xy)
            prev = cost
        j = prev.argmin()
        for k in reversed(range(len(ids))):
            result[ids[k]] = choices[k][j]
            if k:
                j = links[k - 1][j]
    return result
