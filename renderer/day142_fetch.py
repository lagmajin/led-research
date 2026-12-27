import json, concurrent.futures
from day140_fetch import root, extract


def fetch():
    records = json.loads((root / "index.json").read_text())
    items = [
        (k, v)
        for k, v in records.items()
        if "Measurements/" in k
        and "DL_NL_" in k
        and "Processed_csv" in k
        and k.endswith("200307.csv")
        and "Horizontal" not in k
    ]
    items.extend((k, v) for k, v in records.items() if "DewPointTemperature/Processed_csv/DL_NL" in k)
    for day in ["200307"]:
        for hour in (10, 12, 15, 16, 9, 11, 13, 14):

            def delta(k):
                h, m, s = map(int, k.split("/")[-1].split("_")[4].split(".")[0].split("-"))
                return abs(h * 3600 + m * 60 + s - hour * 3600)

            k = min([k for k in records if "Sky_" + day in k and k.endswith(".hdr")], key=delta)
            print(k, flush=True)
            items.append((k, records[k]))
        with concurrent.futures.ThreadPoolExecutor(7) as pool:
            list(pool.map(extract, items))


if __name__ == "__main__":
    fetch()
