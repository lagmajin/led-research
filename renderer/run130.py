"""Reproduce #130 once the #128 CC0 props, HDRI and libraries are available."""

import argparse
from study128_run import launch, cache_ok, FINE, DSK


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--render", action="store_true")
    p.add_argument("--replace", action="store_true")
    p.add_argument("--measure", action="store_true")
    a = p.parse_args()
    if not (a.render or a.measure):
        p.print_help()
        return
    if a.render:
        if a.replace or not cache_ok("cafe-ch-test"):
            args = FINE.replace("depth 24", "depth -1").replace("--ch .22", "--ch .022")
            launch("candle128.py", "--name", "cafe-ch-test", *args.split())
        launch("study128_develop.py", "cafe-ch-test", *DSK.split())
        for tag, flags in [
            ("tea", "--tea 1"),
            ("silver", "--tea 1 --metal silver"),
            ("light", "--tea .35 --metal silver"),
            ("patch", "--tea .35 --metal silver --patch --blocks 128 --spp 256 --seed 65120"),
            ("dark", "--tea .35 --metal silver --patch --blocks 32 --spp 256 --seed 65120 --off"),
            ("detail-old", "--detail --blocks 24"),
            ("detail", "--detail --tea .35 --metal silver --blocks 24"),
        ]:
            name = "t130-" + tag
            if a.replace or not cache_ok(name):
                launch("table130.py", name, *flags.split())
            if tag not in ("patch", "dark"):
                launch("study128_develop.py", name, *DSK.split())
        launch("merge130.py")
        launch("study128_develop.py", "t130-combined", *DSK.split())
        launch("print130.py", "cafe-ch-test", "t130-light", "t130-combined")
    if a.measure:
        for script in ("bench130", "inspect130", "results130"):
            launch(script + ".py")


if __name__ == "__main__":
    main()
