from pathlib import Path
import urllib.request, hashlib, zipfile, io, xml.etree.ElementTree as ET
import numpy as np
import subprocess, urllib.error

specs = [
    (
        "https://sirs-e.com/wp-content/uploads/2017/04/ies-acuvivid-5500.zip",
        "ies-acuvivid-5500.ies",
        "acuvivid.ies",
        "54239205c412b5b071e33fc10fb65cfe3926684f19d8588a725a5dad05abc33c",
    ),
    (
        "https://sirs-e.com/wp-content/uploads/2019/10/ACUVIVID-24CV55-SPDX.zip",
        "ACUVIVID-24CV55-SPDX/11714176-11714176.22.spdx",
        "acuvivid.spdx",
        "23db51350e2e911fd76289c39811a1cc143651de40e61c47ae7d42b001f2e5b8",
    ),
]


def fetch(p=None):
    p = Path(__file__).resolve().parent / "local-data" if p is None else Path(p)
    p.mkdir(exist_ok=True)
    for url, member, name, expected in specs:
        try:
            data = urllib.request.urlopen(url, timeout=30).read()
        except urllib.error.HTTPError as e:
            if e.code != 403:
                raise
            data = subprocess.check_output(["curl", "-fsSL", "--max-time", "30", url])
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            payload = z.read(member)
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(name + " changed; inspect provenance")
        (p / name).write_bytes(payload)
        print("saved", p / name, expected)
    tree = ET.parse(p / "acuvivid.spdx")
    items = tree.findall(".//{*}SpectralData")
    a = np.array([[float(x.attrib["wavelength"]), float(x.text)] for x in items])
    assert len(a) == 501 and np.all(np.diff(a[:, 0]) > 0) and np.all(a[:, 1] >= 0)
    np.savetxt(p / "acuvivid.csv", a, delimiter=",", fmt=["%.1f", "%.16g"])
    print("saved", p / "acuvivid.csv", "unit: spectral flux as in SPDX")


if __name__ == "__main__":
    fetch()
