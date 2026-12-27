from race132 import base, config, ready, sample, folder, np, json

SEEDS = (135001, 135101, 135201)
HOLD = (135301, 135401, 135501)
VALID = (135601, 135701, 135801)


def run(seeds=SEEDS):
    base.flame.register(model="zoned", ch_scale=0.022, bent=True)
    a = config("C")
    s = ready(a)
    sample(s, a, -1)
    for seed in seeds:
        a.seed = seed
        a.times = []
        while sum(a.times) < 20:
            i = len(a.times)
            v, dt = sample(s, a, i)
            a.times.append(dt)
            np.save(folder / f"r135-{seed}-C-{i}.npy", v)
        print(seed, len(a.times), sum(a.times[:-1]), flush=True)
        (folder / f"r135-{seed}-C.json").write_text(json.dumps(a.times))


if __name__ == "__main__":
    run()
