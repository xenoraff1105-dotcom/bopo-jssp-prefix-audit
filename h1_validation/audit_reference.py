"""Match published lower/upper bounds to each BOPO instance operation by operation."""
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REV = "cee951e41cc96410e39e4e40c6eed4ae525e4892"
BASE = f"https://raw.githubusercontent.com/ScheduleOpt/benchmarks/{REV}/jobshop"


def main():
    table = HERE / "public_bounds.json"
    if not table.exists():
        table.write_bytes(urlopen(BASE + "/solutions/bks.json", timeout=60).read())
    public = {x["instance"]: x for x in json.loads(table.read_bytes())}
    def check(path):
        row = json.loads(path.read_bytes())
        name = row["name"]
        key = name + "js" if name.startswith("ta") else name
        contents = urlopen(f"{BASE}/instances/json/{key}.json", timeout=60).read()
        data = json.loads(contents)
        assert (data["jobs"], data["machines"]) == (row["n_jobs"], row["n_machines"])
        expected = {(j,k,m,d) for j, (ms, ds) in enumerate(zip(row["machines"], row["durations"]))
                    for k, (m,d) in enumerate(zip(ms,ds))}
        ops = data["operations"]
        assert len(ops) == len(expected)
        assert {(o["job"],o["step"],o["machine"],o["duration"]) for o in ops} == expected
        assert public[key]["lower_bound"] <= public[key]["upper_bound"] <= row["bks"]
        return dict(name=name, public_id=key, global_lb=public[key]["lower_bound"],
                    public_bks=public[key]["upper_bound"], official_ref=row["bks"],
                    instance_sha256=hashlib.sha256(contents).hexdigest(), revision=REV)
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(check, sorted((ROOT / "h1_probe/results/greedy").glob("*.json"))))
    assert len(rows) == 40
    with (HERE / "reference_match.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Matched {len(rows)} instances, {sum(r['public_bks'] < r['official_ref'] for r in rows)} improved references.")


if __name__ == "__main__":
    main()
