"""Search fixed-prefix schedules and recheck each returned witness with integer dispatch."""
import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]


def replay(instance, actions):
    n, m = instance["n_jobs"], instance["n_machines"]
    ptr, jobs, macs = [0]*n, [0]*n, [0]*m
    for j in actions:
        k = ptr[j]
        machine = instance["machines"][j][k]
        end = max(jobs[j], macs[machine]) + instance["durations"][j][k]
        jobs[j] = macs[machine] = end
        ptr[j] += 1
    return ptr, jobs, macs


def reference_order(instance):
    n, m = instance["n_jobs"], instance["n_machines"]
    source = ROOT / "vendor/BOPO/JSP/benchmarks" / instance["benchmark"] / (instance["name"] + ".jsp")
    machine_order = [list(map(int, row.split())) for row in source.read_text().splitlines()[n+2:] if row.strip()]
    succ = [[] for _ in range(n*m)]
    degree = [0]*(n*m)
    for chain in [list(range(j*m, (j+1)*m)) for j in range(n)] + machine_order:
        for u, v in zip(chain, chain[1:]):
            succ[u].append(v)
            degree[v] += 1
    ready = [u for u in range(n*m) if not degree[u]]
    order = []
    while ready:
        u = ready.pop()
        order.append(u)
        for v in succ[u]:
            degree[v] -= 1
            if degree[v] == 0:
                ready.append(v)
    assert len(order) == n*m
    return order


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(path, iterations, out, exe, prior, selected, recipe):
    data = read(path)
    n, m = data["n_jobs"], data["n_machines"]
    ref = reference_order(data)
    full = data["actions"]
    assert max(replay(data, full)[1]) == data["makespan"]
    trace_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    previous = {}
    if prior and (prior/path.name).is_file():
        earlier = read(prior/path.name)
        if selected and earlier.get("trace_sha256") != trace_sha:
            raise ValueError(f"Prior schedule comes from a different trace: {path.name}")
        previous = {r["percent"]:r["best_tail"] for r in earlier["cuts"]}
    recorded = {}
    if recipe:
        recorded = {r["percent"]:r for r in read(recipe/path.name)["cuts"]}
    task = " ".join(f"{q} {d}" for qs, ds in zip(data["machines"], data["durations"]) for q, d in zip(qs, ds))
    rows = []
    for percent in ([50,40] if selected else [70, 60, 50, 40, 20]):
        cut = n*m*percent//100
        pref = full[:cut]
        ptr, jobs, macs = replay(data, pref)
        lower = max((jobs[j] + sum(data["durations"][j][ptr[j]:]) for j in range(n)))
        for j in range(n):
            for k in range(ptr[j], m):
                macs[data["machines"][j][k]] += data["durations"][j][k]
        lower = max(lower, max(macs))
        candidates = {"winner" if selected else "greedy": full[cut:], "reference_order": [u//m for u in ref if u%m >= ptr[u//m]]}
        if percent in previous:
            candidates["previous_search"] = previous[percent]
        cp_path = ROOT / "h1_validation/certificates" / path.name
        if not selected and cp_path.exists() and (not recorded or "cp_sat_warm" in recorded[percent]["warm_objectives"]):
            cp = next(row for row in read(cp_path)["cuts"] if row["percent"] == percent)
            candidates["cp_sat_warm"] = cp["best_tail"]
            lower = max(lower, cp["lower"])
        tail_dir = "tails" if percent == 60 else f"tails_{percent}"
        sample = ROOT / "h1_probe/results" / tail_dir / path.name
        if not selected and sample.exists() and (not recorded or "sample_warm" in recorded[percent]["warm_objectives"]):
            candidates["sample_warm"] = read(sample)["best_tail_actions"]
        if rows:
            candidates["nested_warm"] = full[cut:rows[-1]["cut"]] + rows[-1]["best_tail"]
        warm_objectives = {}
        for label, tail in candidates.items():
            done, ready, _ = replay(data, pref+tail)
            assert done == [m]*n
            warm_objectives[label] = max(ready)
        if recorded:
            assert warm_objectives == recorded[percent]["warm_objectives"] and lower == recorded[percent]["lower_used"]
        seed = 20261202 + 100*percent + int(path.stem[-2:]) + (1000 if data["benchmark"] == "DMU" else 0)
        header = f"{n} {m} {iterations} {seed} {lower} {cut} {len(candidates)}\n"
        inputs = [task, " ".join(map(str, pref))] + [" ".join(map(str, v)) for v in candidates.values()]
        start = time.perf_counter()
        output = subprocess.run([str(exe)], input=header+"\n".join(inputs), text=True, check=True, capture_output=True)
        elapsed = time.perf_counter()-start
        values = list(map(int, output.stdout.split()))
        value, tail = values[0], values[1:]
        done, ready, _ = replay(data, pref+tail)
        assert done == [m]*n and lower <= value == max(ready) <= min(warm_objectives.values())
        rows.append(dict(percent=percent, cut=cut, lower_used=lower, upper=value, best_tail=tail,
                         warm_objectives=warm_objectives, iterations_cap=iterations, seed=seed, seconds=round(elapsed,3)))
    result = {"name": path.stem, "trace_sha256":trace_sha, "cuts": rows[::-1]}
    tmp = out / (path.stem + ".tmp")
    tmp.write_text(json.dumps(result, separators=(",", ":")), encoding="utf-8")
    tmp.replace(out/path.name)
    return path.stem, [(r["percent"], min(r["warm_objectives"].values())-r["upper"]) for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--exe", type=Path, default=BASE/"critical_blocks.exe")
    parser.add_argument("--prior", type=Path, help="Validated incumbent JSONs for a second pass")
    parser.add_argument("--recipe", type=Path, help="Reproduce the warm sources available during an earlier run")
    parser.add_argument("--selected-k512", action="store_true", help="Use the K=512 winner, cuts 40/50; exclude all greedy CP bounds and BOPO tail samples.")
    args = parser.parse_args()
    if args.out is None:
        args.out = BASE/("selected_k512" if args.selected_k512 else "results")
    args.out.mkdir(exist_ok=True, parents=True)
    source = ROOT/("h1_bounds/k512/trajectories" if args.selected_k512 else "h1_probe/results/greedy")
    paths = sorted(source.glob("*.json"))
    if args.names:
        paths = [p for p in paths if p.stem in args.names]
    else:
        assert len(paths) == 40
    with ThreadPoolExecutor(args.workers) as pool:
        for result in pool.map(partial(run, iterations=args.iterations, exe=args.exe, out=args.out, prior=args.prior,
                                       selected=args.selected_k512, recipe=args.recipe), paths):
            print(*result, flush=True)


if __name__ == "__main__":
    main()
