from day147_fetch import day140_fetch, fetch_range, root, json, extract, concurrent, Path

out = Path(__file__).parent / "output148"
out.mkdir(exist_ok=True)
cases = [(9, 160), (17, 158), (13, 159), (11, 160)]


def task(row):
    day, h = row

    def delta(k):
        a, b, c = map(int, k.split("/")[-1].split("_")[4].split(".")[0].split("-"))
        return abs(a * 3600 + b * 60 + c - h * 360)

    k = min((k for k in records if f"ImagesFOV/Raw_hdr/DL_NL_Desk1_2003{day:02}_" in k), key=delta)
    assert delta(k) <= 6
    print(k, flush=True)
    extract((k, records[k]))
    (out / f"{day}_{h}.hdr").write_bytes((root / k).read_bytes())


if __name__ == "__main__":
    records = json.loads((root / "index.json").read_text())
    day140_fetch.get = fetch_range
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(task, cases))
