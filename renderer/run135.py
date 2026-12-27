"""After #132 reference and #130 scene. Separate processes for scene registrations."""

import os, sys, subprocess
from pathlib import Path


def run(*args):
    subprocess.run(
        [sys.executable, *args],
        cwd=Path(__file__).parent,
        env=dict(os.environ, OPENBLAS_NUM_THREADS="1"),
        check=True,
    )


if __name__ == "__main__":
    run("full135.py")
    run("local135.py")
    run("gate135.py")
    run("precision135.py")
    run("-c", "from full135 import run,HOLD;run(HOLD)")
    run("-c", "from local135 import run;from full135 import HOLD;run(HOLD)")
    run("analysis135.py")
    run("-c", "from full135 import run,VALID;run(VALID)")
    run("-c", "from full135 import VALID;from local135 import run;run(VALID)")
    run("analysis135.py", "--validate")
