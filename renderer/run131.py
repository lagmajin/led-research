"""After #130. Fresh processes isolate emission partitions and scene registrations."""

import argparse
from study128_run import launch, cache_ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--extract", action="store_true")
    p.add_argument("--probes", action="store_true")
    p.add_argument("--race", action="store_true")
    p.add_argument("--gallery", action="store_true")
    p.add_argument("--replace", action="store_true")
    a = p.parse_args()
    if not any([a.extract, a.probes, a.race, a.gallery]):
        p.print_help()
        return
    if a.extract:
        launch("spectrum131.py")

    def probe(key, options):
        n = "q131-" + key
        if a.replace or not cache_ok(n):
            launch("tea131.py", n, *options.split())

    if a.probes:
        launch("verify131.py")
        for route in ["all", "env", "surface", "other", "nee"]:
            for i, v in enumerate(["0", ".42"]):
                probe(
                    route + str(i),
                    f"--route {route} --mix {v} --patch 1000 740 140 25 --spp 1024 --blocks 8 --seed 22220",
                )
        for i, m in enumerate(["--mix 0", "--mix .32", "--mix .32 --mis"]):
            probe(
                "test" + str(i),
                "--measured .18 --brush --patch 1000 740 140 25 --blocks 8 --spp 2048 --seed 38400 " + m,
            )
        for i, m in enumerate(["", "--brush", "--brush --grain"]):
            probe(
                "polish" + str(i),
                "--patch 1136 912 480 160 --spp 256 --blocks 8 --seed 98400 --mix 0 --measured .18 " + m,
            )
            probe(
                "macro" + str(i), "--macro --spp 32 --blocks 16 --seed 98800 --mix 0 --measured .18 " + m
            )
    if a.race:
        for name, options in [("race", []), ("local", ["--crop"])]:
            if a.replace or not all(cache_ok("q131-" + name + str(i)) for i in (0, 1)):
                launch("race131.py", *options)
    if a.gallery:
        launch("analysis131.py", "race", "local")
        launch("board131.py")


if __name__ == "__main__":
    main()
