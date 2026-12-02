"""Compute independently checkable prefix-specific lower bound records."""
import argparse
import ctypes as ct
import hashlib
import itertools
import json
import os
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "results"
SOURCE_SHA = hashlib.sha256((HERE / "bound.cpp").read_bytes()).hexdigest()
INT_P = ct.POINTER(ct.c_int)
STATS = ["horizon_tests", "rounds", "machine_arcs_added", "path_or_work_rejects",
         "pair_rejects", "energy_edge_rejects", "nonpreemptive_window_rejects"]


def load_library():
    lib = ct.CDLL(str(HERE / "build" / ("bound.dll" if os.name == "nt" else "bound.so")))
    for name in ("conditional_lower", "reject_horizon"):
        fn = getattr(lib, name)
        fn.restype = ct.c_int
        fn.argtypes = [ct.c_int, ct.c_int, INT_P, INT_P, INT_P, ct.c_int, ct.c_int, INT_P]
    return lib


def intvec(data):
    return (ct.c_int * len(data))(*data)


def compact_hash(obj):
    payload = json.dumps(obj, ensure_ascii=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def publish(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def small_oracle(lib):
    """Enumerate every job-index action continuation: the minimum leaf is exact."""
    counts = Counter()
    start = time.perf_counter()
    def check(machines, durations):
        jobs, macs = len(machines), len(machines[0])
        route, cost = intvec(sum(machines, [])), intvec(sum(durations, []))
        pbuf = intvec([0] * (jobs * macs))
        stats = intvec([0]*len(STATS))
        def enumerate_tree(t, indices, job_ready, mac_ready):
            children = []
            for j in range(jobs):
                k = indices[j]
                if k == macs:
                    continue
                m = machines[j][k]
                jr, mr = job_ready[:], mac_ready[:]
                jr[j] = mr[m] = max(jr[j], mr[m]) + durations[j][k]
                indices[j] += 1
                pbuf[t] = j
                children.append(enumerate_tree(t+1, indices, jr, mr))
                indices[j] -= 1
            best = min((c[0] for c in children), default=max(job_ready))
            worst = max((c[1] for c in children), default=max(job_ready))
            params = (jobs, macs, route, cost, pbuf, t)
            lower = lib.conditional_lower(*params, worst, stats)
            assert 0 <= lower <= best <= worst, (machines, durations, list(pbuf)[:t], lower, best)
            counts["prefixes"] += 1
            counts["exact_certificates"] += int(lower == best)
            if not children:
                counts["complete_paths"] += 1
            # Check every feasible horizon up to the worst leaf, plus one extra.
            for horizon in range(best, worst + 2):
                assert not lib.reject_horizon(*params, horizon, stats), (list(pbuf)[:t], best, horizon)
                counts["feasible_horizons_checked"] += 1
            if best:
                counts["rejected_opt_minus_one"] += bool(lib.reject_horizon(*params, best-1, stats))
            return best, worst
        enumerate_tree(0, [0]*jobs, [0]*jobs, [0]*macs)
        counts["instances"] += 1

    orders = list(itertools.permutations(range(2)))
    for r1, r2 in itertools.product(orders, repeat=2):
        for costs in itertools.product((1, 2), repeat=4):
            check([list(r1), list(r2)], [list(costs[:2]), list(costs[2:])])
    rng = random.Random(20261202)
    for n,m in [(3,2)]*6 + [(2,3)]*6 + [(3,3)]*8:
        check([rng.sample(range(m),m) for _ in range(n)],
              [[rng.randint(1,7) for _ in range(m)] for _ in range(n)])
    out = dict(source_sha256=SOURCE_SHA, false_rejections=0, elapsed_seconds=time.perf_counter()-start, **counts)
    publish(HERE / "oracle_test.json", out)
    return out


def certify_one(spec, lib):
    category, path, percent = spec
    row = json.loads(path.read_text())
    n, m = row["n_jobs"], row["n_machines"]
    routes, costs, actions = row["machines"], row["durations"], row["actions"]
    assert len(routes) == len(costs) == n and len(actions) == n*m
    assert all(isinstance(x,int) and x > 0 for job in costs for x in job)
    assert all(sorted(job) == list(range(m)) for job in routes)
    cut = n*m*percent // 100
    prefix = actions[:cut]
    digest = compact_hash([routes, costs, prefix])
    target = OUT / category / row["name"] / f"p{percent}_{digest}.json"
    if target.exists():
        old = json.loads(target.read_text())
        if old["source_sha256"] == SOURCE_SHA:
            return old
    job_ready, mac_ready, indices = [0]*n, [0]*m, [0]*n
    for j in actions:
        assert 0 <= j < n and indices[j] < m
        k = indices[j]
        machine = routes[j][k]
        job_ready[j] = mac_ready[machine] = max(job_ready[j], mac_ready[machine]) + costs[j][k]
        indices[j] += 1
    upper = max(job_ready)
    assert indices == [m]*n and upper == row["makespan"]
    params = (n,m,intvec(sum(routes,[])),intvec(sum(costs,[])),intvec(prefix),cut)
    stats = intvec([0]*len(STATS))
    start = time.perf_counter()
    lower = lib.conditional_lower(*params, upper, stats)
    audit = intvec([0]*len(STATS))
    assert 0 < lower <= upper
    assert lib.reject_horizon(*params, lower-1, audit)
    assert not lib.reject_horizon(*params, lower, audit)
    result = dict(name=row["name"], benchmark=row["benchmark"], n_jobs=n, n_machines=m,
                  category=category, percent=percent, cut=cut, prefix_sha256=digest,
                  source_sha256=SOURCE_SHA, propagation_lower=lower,
                  witnessed_upper=upper, elapsed_seconds=time.perf_counter()-start,
                  counters=dict(zip(STATS, stats)), horizon_rejected=lower-1)
    publish(target, result)
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    lib = load_library()
    if args.self_test:
        print(json.dumps(small_oracle(lib)))
        return
    audit = json.loads((HERE / "oracle_test.json").read_text())
    assert audit["source_sha256"] == SOURCE_SHA and audit["false_rejections"] == 0
    specs = []
    for kind, folder, percents in [
        ("greedy", ROOT/"h1_probe/results/greedy", (20,40,50,60,70)),
        ("k512", ROOT/"h1_bounds/k512/trajectories", (40,50))]:
        for path in sorted(folder.glob("*.json")):
            specs.extend((kind, path, p) for p in percents)
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(partial(certify_one, lib=lib), specs))
    by_category = Counter(row["category"] for row in results)
    summary = dict(source_sha256=SOURCE_SHA, run_wall_seconds=time.perf_counter()-start,
                   workers=args.workers, counts=dict(by_category),
                   total_certificate_seconds=sum(r["elapsed_seconds"] for r in results),
                   max_certificate_seconds=max(r["elapsed_seconds"] for r in results),
                   records=results)
    publish(HERE / "certificates.json", summary)
    print({k:v for k,v in summary.items() if k != "records"})


if __name__ == "__main__":
    main()
