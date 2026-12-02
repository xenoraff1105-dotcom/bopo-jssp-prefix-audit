"""Compare one same-machine substitution at paired high/low congestion steps.

Matching reads only pre-decision variables and the observed greedy action.
Critical-path status is attached after selecting the pairs. Regenerate the
input step table first with h1_bounds/analyze.py.
"""
import csv
import gzip
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from run_probe import BASE, JSP, decode, empty_rollout, fork, integer_replay, model, read_instance, write_json

RESULTS = BASE / "results"
SEED = 20261202
BOOTSTRAPS = 10000


def load_steps():
    data = defaultdict(list)
    path = BASE.parent / "h1_bounds" / "results" / "steps.csv.gz"
    with gzip.open(path, "rt") as f:
        for row in csv.DictReader(f):
            data[row["name"]].append(dict(t=int(row["step"]) - 1, job=int(row["job"]),
                choices=int(row["choices"]), score=float(row["candidate_pair_collision"]),
                rivals=int(row["same_machine_rivals"]), critical=int(row["critical"])))
    return data


def match(rows, name):
    rng = random.Random(SEED + int(name[-2:]) + (1000 if name.startswith("dmu") else 0))
    n = len(rows)
    selected = []
    for stage, deciles in (("middle", range(4, 7)), ("end", range(7, 10))):
        pairs = []
        for d in deciles:
            eligible = [r for r in rows[d * n // 10:(d + 1) * n // 10] if r["choices"] >= 2]
            if not eligible:
                continue
            scores = sorted(r["score"] for r in eligible)
            rank = math.ceil(len(scores) / 4)
            lows = [r for r in eligible if r["rivals"] and r["score"] <= scores[rank - 1]]
            highs = [r for r in eligible if r["rivals"] and r["score"] >= scores[-rank]]
            pairs.extend((high, low, d) for high in highs for low in lows
                         if high["choices"] == low["choices"] and high["score"] > low["score"])
        if pairs:
            high, low, d = rng.choice(pairs)
            for group, row in (("high", high), ("low", low)):
                selected.append(dict(**row, group=group, stage=stage, decile=d, possible_pairs=len(pairs)))
    return sorted(selected, key=lambda row: row["t"])


@torch.inference_mode()
def run_instance(record, selected, encoder, decoder):
    name = record["name"]
    source = JSP / "benchmarks" / record["benchmark"] / (name + ".jsp")
    data = read_instance(source, "cpu")
    embed = encoder(data["x"], job_edges=data["job_edges"], mac_edges=data["mac_edges"])
    original = record["actions"]
    total = len(original)
    saved = empty_rollout(data, 1, "cpu", embed)
    previous = 0
    interventions = []
    for row in selected:
        t = row["t"]
        saved, actions = decode(saved, range(previous, t), total, decoder, embed)
        assert actions[0].tolist() == original[previous:t]
        previous = t
        env, state, mask, last, h, c = fork(data, saved, 1, "cpu", embed)
        ops = env.ops
        logits, (h, c) = decoder(embed[ops], state, last, h, c)
        logits = (logits + mask.log())[0]
        greedy = int(logits.argmax())
        assert greedy == original[t] == row["job"]
        machines = env.machines[ops[0]]
        m = machines[greedy]
        # The official environment stores float times normalized by max cost.
        # Convert them to integer processing units to match the replay tie rule.
        job_ready = torch.round(env.j_ct[0] * env._factor).long()
        machine_ready = torch.round(env.m_ct[0, m] * env._factor).long()
        start = torch.maximum(job_ready[greedy], machine_ready)
        eligible = env.mask[0] & (machines == m) & (job_ready <= start)
        eligible[greedy] = False
        assert int(eligible.sum()) == row["rivals"]
        choice = int(logits.masked_fill(~eligible, -torch.inf).argmax())
        probs = logits.softmax(-1)
        chosen = torch.tensor([choice], dtype=torch.long)
        last = embed[ops.gather(1, chosen[:, None])]
        mask = env(chosen, state)
        final, tail = decode((env, state, mask, last, h, c), range(t + 1, total), total, decoder, embed)
        tail = tail[0].tolist()
        ms = integer_replay(record["machines"], record["durations"], original[:t] + [choice] + tail)
        assert abs(final[0].makespan.item() - ms) < 0.2
        delta = ms - record["makespan"]
        interventions.append(dict(**row, replacement=choice, original_makespan=record["makespan"],
            counterfactual_makespan=ms, signed_delta=delta, absolute_delta=abs(delta),
            signed_pct=100*delta/record["makespan"], absolute_pct=100*abs(delta)/record["makespan"],
            original_action_probability=probs[greedy].item(),
            replacement_probability=probs[choice].item(), tail_after_replacement=tail))
    return dict(name=name, benchmark=record["benchmark"], n_jobs=record["n_jobs"],
                n_machines=record["n_machines"], interventions=interventions)


def summarize(records, scope):
    instances = defaultdict(list)
    all_pairs = []
    for record in records:
        groups = defaultdict(dict)
        for row in record["interventions"]:
            if scope == "both" or row["stage"] == scope:
                groups[row["stage"]][row["group"]] = row
        if not groups:
            continue
        values = []
        for group in groups.values():
            hi, lo = group["high"], group["low"]
            pair = dict()
            for k in ("signed_pct", "absolute_pct", "signed_delta", "absolute_delta", "critical", "score"):
                pair["high_"+k], pair["low_"+k] = hi[k], lo[k]
                pair["high_minus_low_"+k] = hi[k] - lo[k]
            all_pairs.append(pair)
            values.append(pair)
        instance = {k: np.mean([row[k] for row in values]) for k in values[0]}
        instances[(record["benchmark"], record["n_jobs"])].append(instance)
    keys = list(all_pairs[0]) if all_pairs else []
    clusters = sum(map(len, instances.values()))
    rng = np.random.default_rng(SEED)
    draws = np.zeros((BOOTSTRAPS, len(keys)))
    estimates = np.zeros(len(keys))
    for rows in instances.values():
        x = np.array([[row[k] for k in keys] for row in rows])
        estimates += x.sum(axis=0) / clusters
        ids = rng.integers(len(rows), size=(BOOTSTRAPS, len(rows)))
        draws += x[ids].sum(axis=1) / clusters
    bounds = np.quantile(draws, [0.025, 0.975], axis=0)
    return dict(matched_pairs=len(all_pairs), matched_instances=clusters,
        metrics={k: dict(mean=estimates[i], ci95=bounds[:,i].tolist()) for i,k in enumerate(keys)})


def main():
    torch.set_num_threads(1)
    encoder, decoder = model("cpu")
    states = load_steps()
    out = RESULTS / "same_machine"
    records = []
    for file in sorted((RESULTS / "greedy").glob("*.json")):
        saved_file = out / file.name
        if saved_file.exists():
            row = json.loads(saved_file.read_text())
        else:
            record = json.loads(file.read_text())
            selected = match(states[record["name"]], record["name"])
            row = run_instance(record, selected, encoder, decoder)
            write_json(saved_file, row)
        records.append(row)
        print(file.stem, len(row["interventions"]), flush=True)
    summary = {scope: summarize(records, scope) for scope in ("both", "middle", "end")}
    critical = defaultdict(list)
    for record in records:
        for row in record["interventions"]:
            critical[(row["group"], row["critical"])].append(row)
    summary["by_original_critical_status"] = {f"{g}_{c}": dict(
        n=len(rows), mean_signed_pct=np.mean([r["signed_pct"] for r in rows]),
        mean_absolute_pct=np.mean([r["absolute_pct"] for r in rows]))
        for (g,c),rows in critical.items()}
    write_json(RESULTS / "same_machine_summary.json", summary)


if __name__ == "__main__":
    main()
