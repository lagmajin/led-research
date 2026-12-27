"""Rebuild the CC BY 4.0 measurements. See experiments/simulation/103-facets/note.md."""

from pathlib import Path
import io, hashlib, zipfile, requests, tifffile
import numpy as np

root = Path(__file__).resolve().parent
out = root / "output103"
dest = root.parent / "experiments/simulation/103-facets"
url = "https://data.uni-hannover.de/dataset/a5715179-7a64-4d24-ab63-2b97477db0a8/resource/18e09d6f-7b75-4801-8b4b-674b57e86d19/download/data_psf_resolution_measurement.zip"


def fetch():
    file = out / "psfs_measured.tif"
    if not file.exists():
        out.mkdir(exist_ok=True)
        r = requests.get(
            url, headers={"Range": "bytes=-7400000"}, stream=True, timeout=90
        )
        r.raise_for_status()
        if r.status_code != 206:
            raise ValueError("Expected ZIP byte range")
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            file.write_bytes(z.read("data_psf_resolution_measurment/psfs_measured.tif"))
    assert (
        hashlib.sha256(file.read_bytes()).hexdigest()
        == "3886b24b76ebdd54f85135fbf63685a36b8188379452344ebe409af1788529e1"
    )
    # camera-research blue center is below measured support. Preserve the
    # actual 550 nm PSFs instead of extrapolating the noisy blue edge.
    waves = np.loadtxt(out / "camera.txt")[:, 0].astype(int)
    assert tuple(waves) == (630, 550, 470)
    x = tifffile.imread(file)
    assert x.shape == (501, 120, 160)
    tiles = x[waves[:2] - 500].reshape(2, 6, 20, 8, 20).transpose(0, 1, 3, 2, 4).copy()
    np.savez_compressed(dest / "measured.npz", tiles=tiles, nm=waves[:2])


if __name__ == "__main__":
    fetch()
