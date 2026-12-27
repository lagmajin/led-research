import json, concurrent.futures
from day140_fetch import root, extract


import day140_fetch, subprocess


def fetch_range(lo, hi):
    for suffix in ["", "?download=1"]:
        r = subprocess.run(
            [
                "curl.exe",
                "-fsSL",
                "--retry",
                "1",
                "--max-time",
                "40",
                "-r",
                f"{lo}-{hi}",
                "https://zenodo.org/records/5919054/files/Data.zip" + suffix,
            ],
            capture_output=True,
        )
        if r.returncode == 0 and len(r.stdout) == hi - lo + 1:
            return r.stdout
    raise RuntimeError(f"range {lo}-{hi}")


def fetch():
    day140_fetch.get = fetch_range
    days = ["200309", "200311", "200304", "200306", "200308"]
    records = json.loads((root / "index.json").read_text())
    items = [
        (k, v)
        for k, v in records.items()
        if "Measurements/" in k
        and "DL_NL_" in k
        and "Processed_csv" in k
        and k.endswith(tuple(day + ".csv" for day in days))
        and "Horizontal" not in k
    ]
    items.extend((k, v) for k, v in records.items() if "DewPointTemperature/Processed_csv/DL_NL" in k)
    items.extend((k, v) for k, v in records.items() if "SkyIrradiance/Raw_csv-txt/DL_NL" in k)
    for day in days:
        for hour in (14, 15, 16):

            def delta(k):
                h, m, s = map(int, k.split("/")[-1].split("_")[4].split(".")[0].split("-"))
                return abs(h * 3600 + m * 60 + s - hour * 3600)

            k = min([k for k in records if "Sky_" + day in k and k.endswith(".hdr")], key=delta)
            print(k, delta(k), flush=True)
            items.append((k, records[k]))
    with concurrent.futures.ThreadPoolExecutor(7) as pool:
        list(pool.map(extract, items))


if __name__ == "__main__":
    fetch()
