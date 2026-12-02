"""Bound the best possible completion after freezing a BOPO construction prefix."""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from ortools.sat.python import cp_model


ROOT = Path(__file__).resolve().parents[1]
GREEDY = ROOT / "h1_probe/results/greedy"
OUT = ROOT / "h1_validation/certificates"
PERCENTS = (20, 40, 50, 60, 70)


def replay(instance, actions):
    n, m = instance["n_jobs"], instance["n_machines"]
    index = [0] * n
    jobs, machines = [0] * n, [0] * m
    starts = {}
    for j in actions:
        k = index[j]
        machine = instance["machines"][j][k]
        start = max(jobs[j], machines[machine])
        starts[j, k] = start
        jobs[j] = machines[machine] = start + instance["durations"][j][k]
        index[j] += 1
    return index, jobs, machines, starts


def reference(instance):
    n, m = instance["n_jobs"], instance["n_machines"]
    path = ROOT / "vendor/BOPO/JSP/benchmarks" / instance["benchmark"] / (instance["name"] + ".jsp")
    lines = [list(map(int, line.split())) for line in path.read_text().splitlines() if line.strip()]
    assert lines[0] == [n, m] and lines[n + 1] == [instance["bks"]]
    for j, row in enumerate(lines[1:n+1]):
        assert row[::2] == instance["machines"][j] and row[1::2] == instance["durations"][j]
    order = lines[n + 2:]
    assert len(order) == m and all(len(row) == n for row in order)
    edges = [[] for _ in range(n*m)]
    degree = [0] * (n*m)
    def edge(a, b):
        edges[a].append(b)
        degree[b] += 1
    for j in range(n):
        for k in range(m - 1):
            edge(j*m+k, j*m+k+1)
    assert sorted(op for row in order for op in row) == list(range(n*m))
    for machine, row in enumerate(order):
        assert all(instance["machines"][op//m][op%m] == machine for op in row)
        for a, b in zip(row, row[1:]):
            edge(a, b)
    ready = [op for op, d in enumerate(degree) if d == 0]
    result = []
    while ready:
        op = ready.pop()
        result.append(op)
        for nxt in edges[op]:
            degree[nxt] -= 1
            if degree[nxt] == 0:
                ready.append(nxt)
    assert len(result) == n*m
    reference_ms = max(replay(instance, [op//m for op in result])[1])
    return result, reference_ms


def solve(instance, ref, pct, budget, warm_tail=None):
    n, m = instance["n_jobs"], instance["n_machines"]
    original = instance["actions"]
    cut = len(original) * pct // 100
    prefix = original[:cut]
    k0, jobs, macs, _ = replay(instance, prefix)
    costs = instance["durations"]
    routes = instance["machines"]
    projected = [op//m for op in ref if op%m >= k0[op//m]]
    candidates = [("greedy", original[cut:]), ("reference_order", projected)]
    if warm_tail is not None:
        candidates.append(("nested_prefix", warm_tail))
    upper, label, hint, best_tail = min(
        (max(state[1]), label, state[3], tail) for label, tail in candidates
        for state in [replay(instance, prefix + tail)]
    )
    model = cp_model.CpModel()
    ends = [int(x) for x in jobs]
    per_machine = [[] for _ in range(m)]
    starts = {}
    for j in range(n):
        for k in range(k0[j], m):
            machine = routes[j][k]
            dur = costs[j][k]
            earliest = max(macs[machine], jobs[j])
            s = model.new_int_var(earliest, upper - sum(costs[j][k:]), f"s_{j}_{k}")
            starts[j, k] = s
            model.add(s >= ends[j])
            ends[j] = s + dur
            per_machine[machine].append(model.new_fixed_size_interval_var(s, dur, f"op_{j}_{k}"))
            model.add_hint(s, hint[j, k])
    for intervals in per_machine:
        if intervals:
            model.add_no_overlap(intervals)
    lower = max(max(jobs[j]+sum(costs[j][k0[j]:]) for j in range(n)),
                max(macs[machine]+sum(costs[j][k] for j in range(n) for k in range(k0[j],m)
                                      if routes[j][k] == machine) for machine in range(m)))
    obj = model.new_int_var(lower, upper, "makespan")
    for end in ends:
        model.add(obj >= end)
    model.minimize(obj)
    model.add_hint(obj, upper)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 20261202
    solver.parameters.max_deterministic_time = budget
    status = solver.solve(model)
    if status in (cp_model.INFEASIBLE, cp_model.MODEL_INVALID):
        raise ValueError(solver.response_stats())
    lower = max(lower, math.ceil(solver.best_objective_bound - 1e-7))
    if status in (cp_model.FEASIBLE, cp_model.OPTIMAL):
        tail = [j for _,j,k in sorted((solver.value(s),j,k) for (j,k),s in starts.items())]
        ms = max(replay(instance, prefix + tail)[1])
        assert ms <= round(solver.objective_value)
        if ms < upper:
            upper, best_tail, label = ms, tail, "cp_sat"
    assert lower <= upper <= instance["makespan"]
    assert len(best_tail) == n*m-cut and replay(instance, prefix+best_tail)[0] == [m]*n
    return dict(percent=pct, cut=cut, lower=lower, upper=upper, source=label,
                status=solver.status_name(status), deterministic_time=solver.response_proto.deterministic_time,
                wall_seconds=solver.wall_time, best_tail=best_tail)


def run(path, budget, out, percents):
    instance = json.loads(path.read_text())
    result_path = out / path.name
    ref, ref_ms = reference(instance)
    assert max(replay(instance, instance["actions"])[1]) == instance["makespan"]
    runs = []
    warm = None
    for pct in sorted(percents, reverse=True):
        if runs:
            cut = len(instance["actions"])*pct//100
            warm = instance["actions"][cut:runs[-1]["cut"]] + runs[-1]["best_tail"]
        runs.append(solve(instance, ref, pct, budget, warm))
    result = dict(name=instance["name"], reference_schedule_makespan=ref_ms,
                  deterministic_budget_per_cut=budget, cuts=runs[::-1])
    tmp = result_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,separators=(",",":")))
    tmp.replace(result_path)
    return instance["name"], [(r["percent"],r["lower"],r["upper"]) for r in runs[::-1]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--budget", type=float, default=0.9, help="CP-SAT deterministic seconds per cut")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--input", type=Path, default=GREEDY)
    parser.add_argument("--cuts", nargs="+", type=int, default=PERCENTS)
    args = parser.parse_args()
    paths = [args.input / (name+".json") for name in args.names] if args.names else sorted(args.input.glob("*.json"))
    if not args.names and len(paths) != 40:
        raise RuntimeError(f"Expected the full 40 instances, found {len(paths)}")
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(partial(run, budget=args.budget, out=args.out, percents=args.cuts), paths):
            print(*result, flush=True)


if __name__ == "__main__":
    main()
