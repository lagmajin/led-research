"""Run after #132, with its independently rendered ROI reference."""

import os, subprocess, sys
from pathlib import Path


def run(*args):
    subprocess.run(
        [sys.executable, *args],
        check=True,
        cwd=Path(__file__).parent,
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
    )


if __name__ == "__main__":
    run("-c", "from race132 import run;run('C',60,series=134)")
    run("race134.py")
    run("shared134.py")
    run("analysis134.py")
    run("analysis134.py", "--shared")
    run("analysis134.py", "--shared", "--local")
    run("audit134.py")
