"""Run after study128_run.py --fetch --verify --render all --measure."""

from study128_run import FINE, DSK, launch, cache_ok
import sys


def main():
    if "--wax" in sys.argv:
        launch("study128_wax_data.py")
        launch("study128_wax.py", "--pow2", "20", "--repeats", "16")
        launch("study128_wax_timing.py")
        launch("study128_beam.py", "--quick")
        for model in ("caption", "optical", "farther", "smooth-scene"):
            launch("study128_beam.py", "--model", model)
        launch("study128_wax_report.py")
        launch("study128_plane.py")
        launch("study128_plane.py", "--large")
    if "--room" in sys.argv:
        launch("study128_depth.py", "--render")
        base = FINE.replace("depth 24", "depth -1")
        shots = {
            "cafe-rr-ref": base.replace("blocks 48", "blocks 256") + " --seed 19800",
            "cafe-ch-test": base.replace("--ch .22", "--ch .022"),
        }
        for s in ("independent", "multijitter", "ldsampler", "stratified"):
            shots["cafe-" + s] = (
                base.replace("spp 32 --blocks 48", "spp 16 --blocks 96") + " --seed 43000 --sampler " + s
            )
        for n, s in shots.items():
            if not cache_ok(n):
                launch("candle128.py", "--name", n, *s.split())
            launch("study128_develop.py", n, *DSK.split())
        launch("study128_compare.py")
        launch("study128_color.py", "cafe-unbound", "cafe-rr-ref", "--exr")
        launch("study128_print.py")
        launch("study128_budget.py")


if __name__ == "__main__":
    main()
