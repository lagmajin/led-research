from day144_fetch import day140_fetch, fetch_range, root, json, extract, concurrent

if __name__ == "__main__":
    day140_fetch.get = fetch_range
    a = json.loads((root / "index.json").read_text())
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(
            pool.map(
                extract,
                [
                    (k, v)
                    for k, v in a.items()
                    if ("DL_NL_Desk" in k and "_Vertical_200315.csv" in k)
                    or k.endswith(
                        (
                            "DL_NL_All_CalibrationFactors.xlsx",
                            "DL_NL_Desk1_200308-200313.txt",
                            "DL_NL_Desk1_200304-200308.txt",
                            "DL_NL_Desk1_200229-200304.txt",
                        )
                    )
                ],
            )
        )
