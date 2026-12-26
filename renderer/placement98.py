"""Deterministic, authored arrangement for the shop89 asset instances. Metres."""

import numpy as np


def _clusters(count, rng, left, right, front, back):
    # Rigid upright bottles fit within a 42 mm radius, including the label.
    # Divide the clear run into close pairs/triples and a few larger gaps.
    gap = rng.uniform(0.098, 0.152, count - 1)
    cuts = []
    i = 0
    while i < count:
        i += int(rng.integers(2, 5))
        if i < count:
            cuts.append(i - 1)
    if not cuts:
        cuts = [count // 2 - 1]
    gap[cuts] += rng.dirichlet(np.full(len(cuts), 5.0)) * (right - left - gap.sum())
    assert gap.min() > 0.084
    xs = np.r_[left, left + gap.cumsum()]
    ys = rng.uniform(front, back, count)
    yaw = rng.normal(12, 24, count)
    yaw[rng.choice(count, max(1, count // 6), replace=False)] += 127
    rng.shuffle(yaw)
    return list(zip(xs, ys, yaw))


def apply(scene, T):
    rng = np.random.default_rng(9801)
    # shop89 has four distinct bottles per instance, each with a local offset.
    # Each bottle's glass group includes the wet interface and meniscus.
    # Apply exactly the same transform to its closure and paper label.
    offsets = (0.298, 0.108, -0.302, -0.092)
    for row, height in enumerate((0.845, 1.355, 1.865, 1.145)):
        if row < 3:
            targets = _clusters(
                20,
                rng,
                -3.66 + rng.uniform(0, 0.22),
                0.91 - rng.uniform(0, 0.26),
                4.604,
                4.846,
            )
            assert all(
                -3.82 + 0.042 < x < 1.02 - 0.042 and 4.52 + 0.042 < y < 4.96 - 0.042
                for x, y, _ in targets
            )
        else:
            targets = _clusters(4, rng, -3.37, -2.75, 3.31, 3.61)
        rng.shuffle(targets)
        for slot, (x, y, angle) in enumerate(targets):
            instance = row * 5 + slot // 4
            kind = slot % 4
            pose = (
                T.translate([float(x), float(y), height])
                @ T.rotate([0, 0, 1], float(angle))
                @ T.rotate([1, 0, 0], 90)
                @ T.translate([-offsets[kind], 0, 0])
            )
            for part in (0, 1, 3):
                scene[f"asset1_{4 * kind + part}_{instance}"]["to_world"] = pose

    # Bar counter lip starts at y=2.97, stools have radius <.25.
    stools = [
        (-3.19, 2.59, 19),
        (-2.39, 2.29, -37),
        (-1.28, 2.68, 6),
        (-0.37, 2.47, -14),
    ]
    for i, (x, y, angle) in enumerate(stools):
        assert y + 0.25 < 2.97 and all(
            np.hypot(x - a, y - b) > 0.50 for a, b, _ in stools[:i]
        )
        scene[f"asset3_0_{i}"]["to_world"] = (
            T.translate([x, y, 0.12])
            @ T.rotate([0, 0, 1], angle)
            @ T.rotate([1, 0, 0], 90)
        )

    # Chair transforms in the original glTF y-up frame, leaving tables and
    # their crockery untouched. Pull each chair away from its own table.
    for part, cx, cz, changes in (
        (
            0,
            -0.014,
            -0.553,
            [
                (0.017, -0.063, 4),
                (-0.037, -0.112, -8),
                (0.032, -0.053, -5),
                (-0.216, -0.013, 6),
            ],
        ),
        (
            2,
            0.084,
            0.528,
            [
                (-0.024, 0.060, -4),
                (0.050, 0.146, 12),
                (-0.028, 0.074, 7),
                (0.023, 0.123, -9),
            ],
        ),
    ):
        for i, (dx, dz, angle) in enumerate(changes):
            obj = scene[f"asset0_{part}_{i}"]
            obj["to_world"] = (
                obj["to_world"]
                @ T.translate([cx + dx, 0, cz + dz])
                @ T.rotate([0, 1, 0], angle)
                @ T.translate([-cx, 0, -cz])
            )
