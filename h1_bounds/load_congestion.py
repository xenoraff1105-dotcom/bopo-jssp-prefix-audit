"""Repeat the congestion analysis with peak queued work / all remaining work."""
import csv
import gzip
import itertools
import json
from pathlib import Path

import numpy as np

from analyze import ROOT, high_weights, summarize


def score_before_action(trace):
    machines = np.asarray(trace["machines"], dtype=int)
    durations = np.asarray(trace["durations"], dtype=int)
    n, m = machines.shape
    jobs = np.arange(n)
    done = np.zeros(n, dtype=int)
    residual = int(durations.sum())
    scores, choices = [], []
    for j in trace["actions"]:
        live = jobs[done < m]
        current = done[live]
        assert j in live
        demand = np.bincount(machines[live, current], weights=durations[live, current], minlength=m)
        assert 0 < demand.max() <= demand.sum() <= residual
        scores.append(demand.max() / residual)
        choices.append(len(live))
        residual -= int(durations[j, done[j]])
        done[j] += 1
    assert residual == 0 and np.all(done == m)
    return np.asarray(scores), np.asarray(choices)


def replay_set(directory, per_step_file):
    rows = []
    with gzip.open(per_step_file, "rt", encoding="utf-8", newline="") as stream:
        for name, elements in itertools.groupby(csv.DictReader(stream), key=lambda x: x["name"]):
            step = list(elements)
            trace = json.loads((directory / f"{name}.json").read_bytes())
            scores, choices = score_before_action(trace)
            assert [int(x["job"]) for x in step] == trace["actions"]
            assert np.array_equal(choices, [int(x["choices"]) for x in step])
            high = high_weights(scores, choices)
            critical = np.asarray([int(x["critical"]) for x in step])
            N = len(step)
            row = dict(name=name, benchmark=trace["benchmark"], n_jobs=trace["n_jobs"],
                       n_machines=trace["n_machines"])
            for region, first in (("full", 0), ("second_half", N // 2)):
                eligible = (choices >= 2) & (np.arange(N) >= first)
                group_weights = {"high": high * eligible, "rest": (1 - high) * eligible}
                assert np.isclose(group_weights["high"].sum(), eligible.sum() * .25)
                for group, weight in group_weights.items():
                    row[f"{region}_{group}_critical_pct"] = 100 * np.average(critical, weights=weight)
                row[f"{region}_critical_difference_pp"] = (row[f"{region}_high_critical_pct"]
                                                          - row[f"{region}_rest_critical_pct"])
                for method in ("basic", "strong"):
                    delta = np.array([int(x[f"{method}_delta"]) for x in step])
                    for group, weight in group_weights.items():
                        row[f"{method}_{region}_{group}_rate"] = np.average(delta, weights=weight) / delta.mean()
            rows.append(row)
    assert len(rows) == len(set(r["name"] for r in rows)) == 40
    return {"summary": summarize(rows), "instances": rows}


def main():
    here = Path(__file__).resolve().parent
    result = {
        "measure": "Before each action, take the maximum across machines of the summed processing "
                   "time of ready job-front operations assigned there, divided by the total duration "
                   "of all not-yet-appended operations.",
        "matching": "Within-instance and within-progress-decile, among steps with >=2 eligible jobs; "
                    "top quartile with fractional weights for tied thresholds vs remaining three quarters.",
        "aggregation": "Equal instance weight. Per-instance delta rates divided by the full-trajectory "
                       "mean growth before between-instance averaging. Critical difference is high minus "
                       "remaining; growth ratio is mean normalized high rate / mean normalized remaining rate.",
        "greedy": replay_set(ROOT / "h1_probe/results/greedy", here / "results/steps.csv.gz"),
        "k512": replay_set(here / "k512/trajectories", here / "k512/results/steps.csv.gz"),
    }
    target = here / "results/load_congestion.json"
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    keys = ["second_half_high_critical_pct", "second_half_rest_critical_pct",
            "second_half_critical_difference_pp", "basic_second_half_high_over_rest",
            "strong_second_half_high_over_rest"]
    for label in ("greedy", "k512"):
        for key in keys:
            d = result[label]["summary"]["groups"]["all"]["metrics"][key]
            print(label, key, round(d["mean"], 3), np.round(d["ci95"], 3))


if __name__ == "__main__":
    main()
