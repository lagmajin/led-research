"""After #132, retain r132-ref-{a,b}.npy and t130-light.json."""

import os, sys, subprocess
from pathlib import Path


def run(*args):
    subprocess.run(
        [sys.executable, *args],
        check=True,
        cwd=Path(__file__).parent,
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
    )


if __name__ == "__main__":
    run("-c", "from race132 import run; run('C',60,series=133)")
    run("pack133.py", "TNE", "21")
    run("-c", "from trace132 import trace;trace('C',8,.56)")
    for k in "NT":
        run("events132.py", k, "8", "512")
    run("analysis133.py")
    run("results133.py")
