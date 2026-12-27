"""Run after #130. Writes r132-* to output128 including full-resolution blocks."""

from pathlib import Path
import subprocess, sys, os


def run(line):
    subprocess.run(
        [sys.executable, *line.split()],
        cwd=Path(__file__).parent,
        check=True,
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
    )


if __name__ == "__main__":
    for args in ("", "--patch", "--focus"):
        run("race132.py " + args)
    for arm in "AC":
        run(f"trace132.py {arm} 4")
        run(f"events132.py {arm} 4 1024")
    run(
        "tea131.py r132-ref --patch 1000 740 140 25 --blocks 32 --spp 4096 --seed 145500 --mix .32 --brush --grain --measured .18 --mis"
    )
    run("analysis132.py")
    run("analysis132.py --focus")
    run("results132.py")
