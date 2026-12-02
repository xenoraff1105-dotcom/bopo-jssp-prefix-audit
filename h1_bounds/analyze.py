"""Diagnose BOPO append-only JSSP trajectories. Requires NumPy.

The two prefix bounds track growing certificates of unavoidably long schedules.
Their increments are not marginal changes in the true optimal makespan.
Run from the repository root: python h1_bounds/analyze.py --self-test
and python h1_bounds/analyze.py after producing all greedy JSON trajectories.
"""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAPS = 10000
SEED = 20261202
STAGES = {"early": (0, .4), "middle": (.4, .7), "end": (.7, 1), "second_half": (.5, 1)}


class Replay:
    def __init__(self, machines, durations):
        self.machines = np.asarray(machines, dtype=int)
        self.durations = np.asarray(durations, dtype=int)
        self.n, self.m = self.machines.shape
        self.jobs = np.arange(self.n)
        self.operations = np.arange(self.m)
        assert self.durations.shape == self.machines.shape and np.all(self.durations > 0)
        assert np.all(np.sort(self.machines, axis=1) == self.operations)
        self.loading = np.concatenate((np.zeros((self.n, 1), dtype=int),
                                       self.durations.cumsum(axis=1)), axis=1)
        self.prefix = self.loading[:, :-1]
        self.tail = self.loading[:, -1:] - self.loading[:, 1:]
        # Table indexed first by machine and then job.
        self.op_on_machine = np.argsort(self.machines, axis=1).T
        self.machine_cost = self.durations[self.jobs, self.op_on_machine]
        self.machine_tail = self.tail[self.jobs, self.op_on_machine]
        self.ptr = np.zeros(self.n, dtype=int)
        self.job_ready = np.zeros(self.n, dtype=int)
        self.mach_ready = np.zeros(self.m, dtype=int)
        self.mach_load = self.machine_cost.sum(axis=1)
        self.prev_job = np.full(self.n, -1)
        self.prev_mach = np.full(self.m, -1)
        self.starts, self.ends, self.parents = [], [], []

    def bounds(self):
        remaining_jobs = self.loading[:, -1] - self.loading[self.jobs, self.ptr]
        basic = max((self.job_ready + remaining_jobs).max(),
                    (self.mach_ready + self.mach_load).max())
        # Earliest starts in each remaining job chain using the fixed machine
        # release times, while relaxing all competition between remaining jobs.
        remaining = self.operations >= self.ptr[:, None]
        delay = np.where(remaining, self.mach_ready[self.machines] - self.prefix, -10**12)
        base = self.job_ready - self.loading[self.jobs, self.ptr]
        heads = self.prefix + np.maximum(np.maximum.accumulate(delay, axis=1), base[:, None])
        heads = heads[self.jobs, self.op_on_machine]
        live = self.op_on_machine >= self.ptr
        costs = np.where(live, self.machine_cost, 0)
        strong = basic
        # For any subset on one machine: min(head) + sum(duration) + min(tail).
        # Evaluate upper level sets of both head and tail, including ties as a set.
        for key, other in ((heads, self.machine_tail), (self.machine_tail, heads)):
            key = np.where(live, key, -1)
            order = np.argsort(-key, axis=1)
            sorted_key = np.take_along_axis(key, order, axis=1)
            other_min = np.minimum.accumulate(np.take_along_axis(other, order, axis=1), axis=1)
            work = np.take_along_axis(costs, order, axis=1).cumsum(axis=1)
            last = np.ones_like(live)
            last[:, :-1] = sorted_key[:, :-1] != sorted_key[:, 1:]
            valid = (sorted_key >= 0) & last
            values = np.where(valid, sorted_key + work + other_min, 0)
            strong = max(strong, values.max())
        return int(basic), int(strong)

    def step(self, j):
        k = self.ptr[j]
        assert 0 <= j < self.n and k < self.m
        m = self.machines[j, k]
        duration = self.durations[j, k]
        start = max(self.job_ready[j], self.mach_ready[m])
        active = self.ptr < self.m
        jobs = self.jobs[active]
        choices = len(jobs)
        fronts = self.machines[jobs, self.ptr[jobs]]
        counts = np.bincount(fronts, minlength=self.m)
        # State measured BEFORE acting. Probability two distinct candidate jobs
        # currently request the same machine.
        congestion = (float(counts @ (counts - 1)) / (choices * (choices - 1))
                      if choices > 1 else 0.)
        # A rival could use the same machine by the selected operation's start.
        rivals = int(np.count_nonzero((fronts == m) & (self.job_ready[jobs] <= start))) - 1
        idx = len(self.ends)
        self.parents.append((self.prev_job[j], self.prev_mach[m]))
        finish = int(start + duration)
        self.starts.append(int(start))
        self.ends.append(finish)
        self.prev_job[j] = self.prev_mach[m] = idx
        self.job_ready[j] = self.mach_ready[m] = finish
        self.ptr[j] += 1
        self.mach_load[m] -= duration
        return choices, congestion, rivals

    def critical_union(self):
        makespan = max(self.ends)
        critical = np.equal(self.ends, makespan)
        for idx in reversed(range(len(critical))):
            if critical[idx]:
                for pred in self.parents[idx]:
                    if pred >= 0 and self.ends[pred] == self.starts[idx]:
                        critical[pred] = True
        return critical


def high_weights(congestion, choices):
    """Top quarter among choices at the same instance/progress decile.

    Ties receive identical fractional membership, preserving exactly 25% exposure.
    Forced steps receive zero weight in both the high and comparison groups.
    """
    n = len(congestion)
    high = np.zeros(n)
    for decile in np.array_split(np.arange(n), 10):
        indices = decile[choices[decile] >= 2]
        if not len(indices):
            continue
        scores = congestion[indices]
        target = len(scores) / 4
        threshold = np.sort(scores)[-math.ceil(target)]
        above = scores > threshold
        tied = scores == threshold
        high[indices] = above + tied * ((target - above.sum()) / tied.sum())
        assert np.isclose(high[indices].sum(), target)
    return high


def diagnose(record):
    replay = Replay(record["machines"], record["durations"])
    actions = record["actions"]
    n = len(actions)
    assert n == replay.n * replay.m
    path = [replay.bounds()]
    states = []
    for action in actions:
        states.append(replay.step(action))
        path.append(replay.bounds())
    assert np.all(replay.ptr == replay.m)
    makespan = max(replay.ends)
    assert makespan == record["makespan"], (record["name"], makespan, record["makespan"])
    raw = np.asarray(path)
    assert raw[-1].tolist() == [makespan, makespan]
    assert np.all(np.diff(raw[:, 0]) >= 0)
    # A bound certified at any ancestor is still valid at a descendant.
    bounds = np.maximum.accumulate(raw, axis=0)
    growth = np.diff(bounds, axis=0)
    assert np.all(growth >= 0) and np.all(growth.sum(axis=0) == makespan - bounds[0])
    choices, congestion, rivals = np.asarray(states).T
    high = high_weights(congestion, choices)
    critical = replay.critical_union()
    row = dict(name=record["name"], benchmark=record["benchmark"], n_jobs=replay.n,
               n_machines=replay.m, makespan=makespan, bks=record["bks"])
    gap_field = "selected_gap_pct" if record.get("budget") == 512 else "greedy_gap_pct"
    row[gap_field] = 100 * (makespan / record["bks"] - 1)
    row["strong_raw_decreases"] = int((np.diff(raw[:, 1]) < 0).sum())
    for col, method in enumerate(("basic", "strong")):
        total = int(growth[:, col].sum())
        row[f"{method}_total_growth"] = total
        for percent in (0, 20, 40, 50, 60, 70, 100):
            row[f"{method}_lb_p{percent}"] = int(bounds[n * percent // 100, col])
        for stage, (a, b) in STAGES.items():
            lo, hi = int(round(a * n)), int(round(b * n))
            change = int(growth[lo:hi, col].sum())
            row[f"{method}_{stage}_pct"] = 100 * change / total if total else None
        for region, cut in (("full", 0.), ("second_half", .5)):
            indices = np.arange(n) >= int(round(cut * n))
            eligible = (choices >= 2) & indices
            for label, weight in (("high", high), ("rest", 1 - high)):
                weight = weight * eligible
                # Normalize each trajectory by its mean stepwise increase.
                mean = np.average(growth[:, col], weights=weight)
                row[f"{method}_{region}_{label}_rate"] = mean * n / total if total else None
                if col == 0:
                    row[f"{region}_{label}_critical_pct"] = 100 * np.average(critical, weights=weight)
                    row[f"{region}_{label}_critical_rival_pct"] = 100 * np.average(
                        critical & (rivals > 0), weights=weight)
            if col == 0:
                row[f"{region}_eligible_pct"] = 100 * eligible.sum() / indices.sum()
            row[f"{method}_{region}_rate_difference"] = (
                row[f"{method}_{region}_high_rate"] - row[f"{method}_{region}_rest_rate"]
                if total else None)
            if col == 0:
                for term in ("critical", "critical_rival"):
                    row[f"{region}_{term}_difference_pp"] = (
                        row[f"{region}_high_{term}_pct"] - row[f"{region}_rest_{term}_pct"])
    details = zip(range(1, n + 1), actions, choices.astype(int), congestion, high,
                  critical.astype(int), rivals.astype(int), bounds[1:, 0], growth[:, 0],
                  bounds[1:, 1], growth[:, 1])
    return row, details


def self_test():
    """Verify prefix-bound admissibility against exhaustive optima on tiny JSSPs."""
    from functools import lru_cache
    rng = np.random.default_rng(SEED)
    checked, full = 0, 0
    for n, m in ((2, 2), (2, 3), (3, 2), (3, 2), (2, 3)):
        machines = np.stack([rng.permutation(m) for _ in range(n)])
        durations = rng.integers(1, 11, size=(n, m))

        @lru_cache(maxsize=None)
        def optimum(ptr, job, mach):
            if sum(ptr) == n * m:
                return max(job)
            options = []
            for j in range(n):
                if ptr[j] == m:
                    continue
                k, machine = ptr[j], machines[j, ptr[j]]
                p2, j2, m2 = list(ptr), list(job), list(mach)
                p2[j] += 1
                j2[j] = m2[machine] = max(job[j], mach[machine]) + durations[j, k]
                options.append(optimum(tuple(p2), tuple(j2), tuple(m2)))
            return min(options)

        def walk(prefix, ancestor=0):
            nonlocal checked, full
            state = Replay(machines, durations)
            for j in prefix:
                state.step(j)
            basic, strong = state.bounds()
            certificate = max(ancestor, strong)
            opt = optimum(tuple(state.ptr), tuple(state.job_ready), tuple(state.mach_ready))
            assert basic <= strong <= certificate <= opt, (prefix, basic, strong, opt)
            checked += 1
            if len(prefix) == n * m:
                full += 1
                assert basic == strong == opt
                # Independent latest-start pass for all zero-slack operations.
                latest = [opt - (v - u) for u, v in zip(state.starts, state.ends)]
                for i in reversed(range(len(prefix))):
                    for pred in state.parents[i]:
                        if pred >= 0:
                            latest[pred] = min(latest[pred], latest[i] - (state.ends[pred] - state.starts[pred]))
                assert np.array_equal(state.critical_union(), np.equal(latest, state.starts))
                return
            for j in np.flatnonzero(state.ptr < m):
                walk(prefix + [j], certificate)
        walk([])
    print(f"Validated {checked} prefixes and {full} full schedules by exhaustive enumeration.")


def summarize(rows):
    rng = np.random.default_rng(SEED)
    cells = {}
    for i, row in enumerate(rows):
        key = f"{row['benchmark']}_{row['n_jobs']}x{row['n_machines']}"
        cells.setdefault(key, []).append(i)
    groups = {}
    variables = [k for k in rows[0] if k.endswith(("_pct", "_rate", "_difference", "_difference_pp"))]
    choices_by_cell = {k: rng.choice(ix, size=(BOOTSTRAPS, len(ix)), replace=True)
                       for k, ix in sorted(cells.items())}
    for key, clusters in [("all", list(cells)), *((c, [c]) for c in cells)]:
        indices = sum((cells[c] for c in clusters), [])
        draws = np.concatenate([choices_by_cell[c] for c in clusters], axis=1)
        result = {}
        for variable in variables:
            values = np.array([r[variable] for r in rows], dtype=float)
            result[variable] = {"mean": float(np.nanmean(values[indices])),
                                "ci95": np.nanquantile(np.nanmean(values[draws], axis=1), [.025, .975]).tolist()}
        for method in ("basic", "strong"):
            for region in ("full", "second_half"):
                high = np.array([r[f"{method}_{region}_high_rate"] for r in rows])
                rest = np.array([r[f"{method}_{region}_rest_rate"] for r in rows])
                ratio = np.nanmean(high[indices]) / np.nanmean(rest[indices])
                sampled = np.nanmean(high[draws], axis=1) / np.nanmean(rest[draws], axis=1)
                result[f"{method}_{region}_high_over_rest"] = {
                    "mean": float(ratio), "ci95": np.nanquantile(sampled, [.025, .975]).tolist()}
        groups[key] = {"n": len(indices), "metrics": result}
    return {"bootstrap": {"unit": "instance", "strata": "benchmark and shape",
                          "repeats": BOOTSTRAPS, "seed": SEED}, "groups": groups}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "h1_probe/results/greedy")
    parser.add_argument("--output", type=Path, default=ROOT / "h1_bounds/results")
    parser.add_argument("--partial", action="store_true", help="Permit exploratory/incomplete instance sets.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    files = sorted(args.input.glob("*.json"))
    if not files:
        raise SystemExit("No greedy instance files found.")
    records = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    if not args.partial:
        from collections import Counter
        expected = {(bench, n, 20): 10 for bench in ("TA", "DMU") for n in (30, 50)}
        assert Counter((r["benchmark"].upper(), r["n_jobs"], r["n_machines"]) for r in records) == expected
        assert len(set(r["name"] for r in records)) == 40
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    with gzip.open(args.output / "steps.csv.gz", "wt", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("name", "step", "job", "choices", "candidate_pair_collision", "high_weight",
                         "critical", "same_machine_rivals", "basic_lb_after", "basic_delta",
                         "strong_lb_after", "strong_delta"))
        for record in records:
            row, steps = diagnose(record)
            rows.append(row)
            writer.writerows((row["name"], *step) for step in steps)
    with (args.output / "instances.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Replayed {len(rows)} instances; results written to {args.output}")


if __name__ == "__main__":
    main()
